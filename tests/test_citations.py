from __future__ import annotations

import time

import pytest

from convoviz.chatgpt.citations import render_text
from convoviz.diagnostics import Diagnostics
from convoviz.model import CITE_CLOSE, CITE_OPEN, Source

OPEN, SEP, CLOSE = "\ue200", "\ue202", "\ue201"


def _render(text: str, meta: dict | None = None):
    return render_text(text, meta or {}, Diagnostics())


def _cite(*ids: int) -> str:
    return CITE_OPEN + ",".join(map(str, ids)) + CITE_CLOSE


def test_content_references_become_sources() -> None:
    marker = f"{OPEN}cite{SEP}turn0search0{SEP}turn0search1{CLOSE}"
    text = f"Fact{marker}. More{marker}."
    ref = {
        "type": "grouped_webpages",
        "matched_text": marker,
        "start_idx": 4,
        "end_idx": 4 + len(marker),
        "items": [
            {
                "url": "https://a.org/x?utm_source=chatgpt.com",
                "title": "A",
                "supporting_websites": [{"url": "https://b.org", "title": "B"}],
            },
        ],
    }
    second = {**ref, "start_idx": text.rindex(marker), "end_idx": text.rindex(marker) + len(marker)}
    block = _render(text, {"content_references": [ref, second]})
    assert block.text == f"Fact{_cite(0, 1)}. More{_cite(0, 1)}."
    assert block.sources == (Source("https://a.org/x", "A"), Source("https://b.org", "B"))


def test_utf16_indices_are_understood() -> None:
    marker = f"{OPEN}cite{SEP}turn0search0{CLOSE}"
    text = f"😀 emoji first{marker}"
    utf16_start = len("😀 emoji first") + 1  # the emoji counts twice in UTF-16
    ref = {
        "type": "webpage",
        "matched_text": marker,
        "start_idx": utf16_start,
        "end_idx": utf16_start + len(marker),
        "url": "https://e.com",
        "title": "E",
    }
    block = _render(text, {"content_references": [ref]})
    assert block.text == f"😀 emoji first{_cite(0)}"


def test_wrong_indices_fall_back_to_matched_text() -> None:
    marker = f"{OPEN}cite{SEP}turn0search0{CLOSE}"
    ref = {
        "type": "webpage",
        "matched_text": marker,
        "start_idx": 999,
        "end_idx": 1010,
        "url": "https://e.com",
    }
    assert _render(f"x{marker}", {"content_references": [ref]}).text == f"x{_cite(0)}"


def test_markers_without_references_use_search_results() -> None:
    meta = {
        "search_result_groups": [
            {
                "entries": [
                    {
                        "url": "https://n.com",
                        "title": "N",
                        "ref_id": {"turn_index": 0, "ref_type": "news", "ref_index": 2},
                    },
                ]
            }
        ]
    }
    block = _render(
        f"Hi{OPEN}cite{SEP}turn0news2{CLOSE} and{OPEN}cite{SEP}turn9search9{CLOSE}.", meta
    )
    assert block.text == f"Hi{_cite(0)} and."
    assert block.sources == (Source("https://n.com", "N"),)


def test_entities_products_and_hidden_spans() -> None:
    entity = f'{OPEN}entity{SEP}["city","Paris","capital of France"]{CLOSE}'
    text = f"Visit {entity}.\ue203hidden-ish\ue204 {OPEN}navlist{SEP}x{SEP}y{CLOSE}"
    assert _render(text).text == "Visit Paris.hidden-ish "
    ref = {"type": "products", "matched_text": "PRODUCTS", "alt": "[Kettle]() and [Pot]()"}
    assert (
        _render("Buy PRODUCTS now", {"content_references": [ref]}).text == "Buy Kettle and Pot now"
    )


def test_file_citations() -> None:
    marker = f"{OPEN}filecite{SEP}turn0file0{CLOSE}"
    ref = {"type": "file", "matched_text": marker, "name": "notes.pdf"}
    block = _render(f"As noted{marker}.", {"content_references": [ref]})
    assert block.text == f"As noted{_cite(0)}."
    assert block.sources == (Source(None, "notes.pdf"),)


def test_legacy_citations_and_placeholders() -> None:
    text = "Old style【11†source】 claim."
    meta = {
        "citations": [
            {"start_ix": 9, "end_ix": 20, "metadata": {"url": "https://old.com", "title": "Old"}}
        ]
    }
    block = _render(text, meta)
    assert block.text == f"Old style{_cite(0)} claim."
    assert (
        _render("Leftover【3†source】 and citeturn0search1turn0news2 text").text
        == "Leftover and  text"
    )


def test_word_cite_is_never_stripped() -> None:
    assert _render("Please cite your sources.").text == "Please cite your sources."


def test_unknown_reference_types_are_reported() -> None:
    diagnostics = Diagnostics()
    ref = {"type": "hologram", "matched_text": "XX", "alt": "alt text"}
    block = render_text("see XX", {"content_references": [ref]}, diagnostics)
    assert block.text == "see alt text"
    assert diagnostics.unknown["content_reference:hologram"] == 1


def test_chart_widget_becomes_a_table() -> None:
    marker = "chartx"
    chart = {
        "meta": {"description": "Share by year"},
        "xKey": "year",
        "series": [{"dataKey": "v", "label": "Share", "valueSuffix": "%"}],
        "data": [{"year": 2025, "v": 10}, {"year": 2026, "v": 12}],
        "formattedData": [{"v": "10.0%"}],
    }
    ref = {
        "type": "client_defined_widget",
        "matched_text": marker,
        "data": {"widget_type": "charts_widget_v2", "content": chart},
    }
    block = render_text(f"Look:{marker}Done.", {"content_references": [ref]}, Diagnostics())
    assert block.text == (
        "Look:\n\nShare by year\n\n| year | Share |\n| --- | --- |\n"
        "| 2025 | 10.0% |\n| 2026 | 12% |\n\nDone."
    )


def test_image_groups_become_page_links() -> None:
    marker = "iturn0image1"
    ref = {
        "type": "image_group",
        "matched_text": marker,
        "images": [
            {"image_result": {"title": "A [cat]", "url": "https://p.example/cat"}},
            {"title": "no link"},
        ],
    }
    block = render_text(f"Cats{marker}", {"content_references": [ref]}, Diagnostics())
    assert block.text == "Cats\n\n- [A \\[cat\\]](<https://p.example/cat>)"


def test_safe_urls_and_sources_footnote() -> None:
    marker = "productsx"
    refs = [
        {"type": "product_link", "matched_text": marker, "safe_urls": ["https://shop.example/a"]},
        {
            "type": "sources_footnote",
            "sources": [
                {"title": "Shop", "url": "https://shop.example/a"},
                {"title": "Review", "url": "https://review.example/b"},
            ],
        },
    ]
    block = render_text(f"Buy{marker}.", {"content_references": refs}, Diagnostics())
    assert block.sources == (
        Source("https://shop.example/a", None),
        Source("https://review.example/b", "Review"),
    )
    assert block.text == f"Buy{CITE_OPEN}0{CITE_CLOSE}.\n\nSources: {CITE_OPEN}1{CITE_CLOSE}"


def test_product_carousels_list_their_products() -> None:
    payload = '{"selections":[["turn9product1","Fallback A"],["turn9product2","Only name"]]}'
    marker = f"{OPEN}products{SEP}{payload}{CLOSE}"
    refs = [
        {
            "type": "products",
            "matched_text": marker,
            "products": [
                {
                    "cite": "turn0product1",
                    "title": "Headphones A",
                    "price": "$99",
                    "merchants": "Shop.example - Seller",
                }
            ],
        }
    ]
    block = _render(f"Options:\n{marker}", {"content_references": refs})
    assert block.text == ("Options:\n\n- **Headphones A** — $99 · Shop.example\n- **Only name**")


def test_blank_lines_in_code_survive_tidying() -> None:
    block = render_text("Before\n\n\n\nAfter\n```\na\n\n\n\nb\n```", {}, Diagnostics())
    assert block.text == "Before\n\nAfter\n```\na\n\n\n\nb\n```"


def test_unknown_widgets_fall_back_to_alt_and_are_reported() -> None:
    ref = {
        "type": "client_defined_widget",
        "matched_text": "w",
        "alt": "(a map)",
        "data": {"widget_type": "maps_widget"},
    }
    diagnostics = Diagnostics()
    block = render_text("Here w.", {"content_references": [ref]}, diagnostics)
    assert block.text == "Here (a map)."
    assert diagnostics.unknown["widget:maps_widget"] == 1


def test_marker_regex_has_no_catastrophic_backtracking() -> None:
    text = f"{OPEN}cite" + SEP * 5000 + "x"  # never closed
    started = time.perf_counter()
    assert render_text(text, {}, Diagnostics()).text == "citex"
    assert time.perf_counter() - started < 1.0


def test_inline_link_markers_become_links() -> None:
    def link(label: str, url: str) -> str:
        return f"{OPEN}url{SEP}{label}{SEP}{url}{CLOSE}"

    text = (
        f"{link('the [docs]', 'https://ex.com/a b?utm_source=chatgpt.com')}, "
        f"{link('', 'https://ex.com/c')} and {link('notes', 'not a url')}."
    )
    assert _render(text).text == (
        r"[the \[docs\]](https://ex.com/a%20b), https://ex.com/c and notes."
    )


# Arrange: two characters that convoviz uses for its own marks, for code and for pictures,
# and one that ChatGPT puts around highlighted text.
@pytest.mark.parametrize("character", ["\ue2f0", "\ue2f3", "\ue203"])
def test_a_private_character_does_not_move_what_comes_after_it(character: str) -> None:
    """Positions in an export count every character of the untouched reply.

    Such characters were once removed first. Every position after one then pointed one place
    too far, so a letter that should be hidden was shown, and one that belongs to the text
    was lost. Nobody would notice that in a long note.
    """
    # Arrange: the character stands in front of the hidden part, and that part is in
    # capitals, so that being off by one leaves a capital or takes the "!".
    text = f"a{character}bcDEF!"
    ref = {"type": "hidden", "start_idx": 4, "end_idx": 7}
    # Act and Assert: exactly the capitals are gone, and the character too. "abcD" would
    # mean that the position was used on the changed text.
    assert _render(text, {"content_references": [ref]}).text == "abc!"


def test_an_old_citation_mark_goes_from_the_text_but_not_from_code() -> None:
    """Old source marks mean nothing in a note, but in code they are what the reply is about.

    They were once removed everywhere. A reply that explained such a mark in inline code
    then showed only two backticks with nothing between them.
    """
    # Arrange: the same mark twice in one sentence, once as text and once as code.
    # Act and Assert: only the one in the text is gone.
    assert (
        _render("It said so【12】, with `【12】` in it.").text == "It said so, with `【12】` in it."
    )
    # Act and Assert: the same for the other form of a leftover mark, which has no brackets.
    assert _render("citeturn0search1 `citeturn0search1`").text == " `citeturn0search1`"


def test_old_markers_stay_in_code_and_go_after_it() -> None:
    """A mark behind the end of a code block is not in the code, though it is on its last line.

    This has a mark in all four places at once, because each is dealt with by another rule:
    in a block, right behind it, in inline code, and in a sentence.
    """
    # Arrange: a number of its own for each mark, so that a failure shows which rule is
    # wrong.
    code = "```\nx = '【1†source】'\n```"
    text = f"{code}【2†source】\n\nThe `【3†source】` mark【4†source】 ends."
    # Act and Assert: the two marks in code stay, and the two in the text go. The block is
    # closed, so the sentence after it is read as text at all.
    assert _render(text).text == f"{code}\n\nThe `【3†source】` mark ends."


# Arrange: what older replies have behind a block: a mark with a full stop, several marks,
# and one after a space. Each of them in no container, in a quote, in a quote in a quote,
# and indented.
@pytest.mark.parametrize("after", ["【1†src】.", "【1†src】【2†src】 ", " 【1†src】;"])
@pytest.mark.parametrize("before", ["", "> ", "> > ", "  "])
def test_a_mark_after_code_never_keeps_the_code_open(before: str, after: str) -> None:
    """A mark right behind the closing fence would keep the code block open.

    Markdown ends a block only at a line with nothing but the fence. With a mark behind it,
    everything up to the end of the reply would look like code. The full stop that ended the
    marked sentence has to go with it, since it does the same harm.
    """
    # Arrange: every line has what the container needs, as the reply would write it.
    code = f"{before}```\n{before}x = 1\n{before}```"
    # Act and Assert: the block ends, and the mark in the text below it is gone as well.
    # That second mark shows that the text is no longer taken for code, where it would stay.
    assert _render(f"{code}{after}\n\nWords【4†source】.").text == f"{code}\n\nWords."


# Arrange: in each case the inner line looks like an end with a mark behind it, but can't
# end the block that is open: its fence is shorter, or of the other sign.
@pytest.mark.parametrize(
    "code",
    [
        "````\n```【1†src】.\n````",
        "~~~\n```【1†src】.\n~~~",
        "```\n~~~【1†src】.\n```",
        "````md\n```\nx = 1\n```【1†src】.\n````",
    ],
)
def test_what_looks_like_the_end_of_the_code_stays_in_it(code: str) -> None:
    """Only the end of the block that is open counts. Any other fence is a part of the code.

    A rule that looked at each line by itself removed the mark from such a line. That
    changed an example of Markdown in a reply about Markdown.
    """
    # Act and Assert: the code is the same to the letter. The mark behind the real end and
    # the one in the text are gone, so the rule did run.
    assert _render(f"{code}【2†src】.\n\nWords【4†source】.").text == f"{code}\n\nWords."


def test_a_mark_in_a_component_with_code_stays() -> None:
    """A ``<CodeBlock>`` is code from its opening to its closing tag, whatever it has in it.

    The fence inside it is part of the example, so a mark behind it has to stay.
    """
    # Arrange: a whole block of Markdown as the code, ending in a line that would lose its
    # mark anywhere else.
    text = '<CodeBlock language="md">\n```\nx\n```【1†src】.\n</CodeBlock>'
    # Act and Assert: nothing at all has changed.
    assert _render(text).text == text


def test_marks_after_code_go_from_an_escaped_part_too() -> None:
    """Code between ``<escape>`` tags needs the same care as any other code block.

    This part of a reply is read by a function of its own, which has to report the marks
    with positions of the whole reply and not of the part.
    """
    # Arrange: a block that would stay open, with text after the escaped part.
    text = "<escape>\n```\nx\n```【1†src】.\n</escape>\n\nWords."
    # Act and Assert: the mark and the tags are gone, and nothing next to them. A position
    # that is off by the start of the part would cut out other characters.
    assert _render(text).text == "```\nx\n```\n\nWords."


def test_many_marks_after_code_are_removed_quickly() -> None:
    """The time must grow with the length of the reply, and not with its square.

    Cutting the marks out one by one would copy the whole text for each of them.
    """
    # Arrange: far more blocks than a reply has, so that a copy of the text for each would
    # be noticed.
    start = time.perf_counter()
    # Act and Assert: every mark is gone, and in a time that a slow computer also keeps.
    assert "【" not in _render("```\nx\n```【1†src】\n" * 50_000).text
    assert time.perf_counter() - start < 5


def test_a_mark_after_code_in_a_list_goes() -> None:
    """In a list, the end of a block is indented, and has to be recognized all the same."""
    # Arrange: the block starts behind the mark of a list, so its last line is two spaces
    # in.
    code = "- ```py\n  x = 1\n  ```"
    # Act and Assert: the block is closed and still in the list.
    assert _render(f"{code}【1†src】.\n\nWords.").text == f"{code}\n\nWords."
