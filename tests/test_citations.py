from __future__ import annotations

import time

import pytest
from factory import render_text

from convoviz.chatgpt.citations import clean_url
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


# Arrange: what can stand behind the parameter: a place on the page, words to highlight, or
# another parameter. In the last one, the parameter belongs to another site.
@pytest.mark.parametrize(
    ("address", "clean"),
    [
        ("https://a.example/x?utm_source=chatgpt.com#prices", "https://a.example/x#prices"),
        (
            "https://a.example/?b=1&utm_source=chatgpt.com#:~:text=kg",
            "https://a.example/?b=1#:~:text=kg",
        ),
        ("https://a.example/?utm_source=chatgpt.com&b=1#top", "https://a.example/?b=1#top"),
        (
            "https://a.example/?utm_source=chatgpt.community#top",
            "https://a.example/?utm_source=chatgpt.community#top",
        ),
    ],
)
def test_the_tracking_mark_goes_from_an_address_with_a_place_on_the_page(
    address: str, clean: str
) -> None:
    """ChatGPT's tracking mark says nothing about the page, wherever it is in the address.

    It was found only at the end of an address or before another parameter, so it stayed in
    every link to a certain place on a page.
    """
    # Act and Assert: only the mark is gone. What follows the "#" still leads to the place.
    assert clean_url(address) == clean


# Arrange: what the first field can hold without naming a page: nothing that is known, or an
# address that can't be linked.
@pytest.mark.parametrize("empty", [{}, {"url": "", "title": " "}, {"url": "about:blank"}])
def test_an_entry_without_a_page_does_not_hide_the_page(empty: dict) -> None:
    """A reference can name its page in several fields, and the first ones may say nothing.

    The first field with any entry was used, even if that was empty. Then the sentence had
    no footnote, although the export knew the page.
    """
    # Arrange: an empty entry in the first field, and the page in the second one.
    page = {"url": "https://a.example/kites", "title": "Kites"}
    ref = {"type": "webpage", "matched_text": "XX", "items": [empty], "sources": [page]}
    # Act
    block = _render("Fact XX.", {"content_references": [ref]})
    # Assert: the footnote is there, and leads to the page.
    assert block.text == f"Fact {_cite(0)}."
    assert block.sources == (Source("https://a.example/kites", "Kites"),)


def test_an_empty_search_result_does_not_replace_a_page() -> None:
    """Two search results can have the same token, and one of them may say nothing.

    The later one counts, which lost the page if that one was empty.
    """
    # Arrange: a page, and after it an entry with the same token and nothing else.
    ref_id = {"turn_index": 0, "ref_type": "search", "ref_index": 1}
    page = {"ref_id": ref_id, "url": "https://a.example/kites", "title": "Kites"}
    meta = {"search_result_groups": [{"entries": [page, {"ref_id": ref_id}]}]}
    # Act
    block = _render(f"Fact{OPEN}cite{SEP}turn0search1{CLOSE}.", meta)
    # Assert: the marker still leads to the page.
    assert block.text == f"Fact{_cite(0)}."
    assert block.sources == (Source("https://a.example/kites", "Kites"),)


def test_a_picture_is_linked_to_itself_if_its_page_has_no_web_address() -> None:
    """A page that can't be linked must not take the picture with it.

    Only one of the two addresses was looked at, and if that was no web address, the picture
    was left out of the note without a word.
    """
    # Arrange: a page that isn't on the web, and the address of the picture itself.
    image = {"url": "about:blank", "content_url": "https://a.example/kite.png", "title": "Kite"}
    ref = {"type": "image_v2", "matched_text": "XX", "images": [image]}
    # Act and Assert: the picture is there, with the address that works.
    assert _render("XX", {"content_references": [ref]}).text == (
        "- [Kite](<https://a.example/kite.png>)"
    )


def test_old_and_new_source_marks_in_one_message_stay_in_their_places() -> None:
    """The positions of both kinds count from the start of the untouched reply.

    The old ones were used after the new ones had already changed the text. So they cut out
    words further on, and put the source there.
    """
    # Arrange: three marks. The first is known to both kinds, as the export may say the same
    # twice; the second only to the old kind, and the third only to the new one.
    text = "Kites fly【1†a】. Boats float【2†b】. Trains roll【3†c】."
    pages = [Source(f"https://{name}.example/", name) for name in ("kites", "boats", "trains")]
    places = [
        (text.index(mark), text.index(mark) + 5) for mark in ("【1†a】", "【2†b】", "【3†c】")
    ]
    new = [
        {
            "type": "webpage",
            "matched_text": text[places[n][0] : places[n][1]],
            "start_idx": places[n][0],
            "end_idx": places[n][1],
            "items": [{"url": pages[n].url, "title": pages[n].title}],
        }
        for n in (0, 2)
    ]
    old = [
        {
            "start_ix": places[n][0],
            "end_ix": places[n][1],
            "metadata": {
                "url": f"{pages[n].url}{'?old' if n == 0 else ''}",
                "title": pages[n].title,
            },
        }
        for n in (0, 1)
    ]
    # Act
    block = _render(text, {"content_references": new, "citations": old})
    # Assert: every word is there, and each mark became the number of its own page. The old
    # address of the first page isn't among the sources, since nothing uses it.
    assert block.text == f"Kites fly{_cite(0)}. Boats float{_cite(2)}. Trains roll{_cite(1)}."
    assert block.sources == (pages[0], pages[2], pages[1])


# Arrange: a block in a quote, in a quote in a quote, and in a quote in a list. In the last
# one, only the inner quote ends, and the outer one goes on.
@pytest.mark.parametrize(
    ("before", "after"), [("> ", ""), ("> > ", ""), ("- > ", ""), ("> > ", "> ")]
)
def test_an_open_block_in_a_quote_ends_with_the_quote(before: str, after: str) -> None:
    """Markdown ends a code block where the quote ends that it is in, also without a fence.

    The block once went on to the next fence. From there on, code was taken for text and
    text for code, so old source marks stayed in the text.
    """
    # Arrange: a block that is never closed. Below the quote there are two marks that have
    # to go, one in the text and one behind another block, and one in code that has to stay.
    below = before.replace("-", " ")
    quote = f"{before}```py\n{below}x = 1"
    code = f"{after}```\n{after}'【9†src】'\n{after}```"
    text = f"{quote}\n{after}\n{after}Words【1†src】.\n\n{code}【2†src】\n\nEnd【3†src】."
    # Act and Assert: the three marks in the text are gone, and all else is the same.
    assert _render(text).text == f"{quote}\n{after}\n{after}Words.\n\n{code}\n\nEnd."


def test_the_end_of_a_block_in_a_quote_may_lack_its_mark() -> None:
    """A reply can forget the ">" before the last line of a block in a quote.

    Read strictly, that line would start another block, up to the end of the reply. So it is
    still taken for the end, and the text below it is read as text.
    """
    # Arrange: the last line of the block has no ">".
    code = "> ```py\n> x = 1\n```"
    # Act and Assert: the mark in the text goes.
    assert _render(f"{code}\n\nWords【1†src】.").text == f"{code}\n\nWords."


# Arrange: what the newer reference can put in place of the old mark: nothing, as its kind is
# not shown; nothing, as it has no page; or a place of no length just before the mark.
@pytest.mark.parametrize(
    "ref",
    [
        {"type": "hidden", "start_idx": 9, "end_idx": 14},
        {"type": "webpage", "start_idx": 9, "end_idx": 14, "items": [{}]},
        {"type": "hidden", "start_idx": 9, "end_idx": 9},
    ],
)
def test_an_old_source_mark_counts_if_the_new_one_says_nothing(ref: dict) -> None:
    """Of two references for the same text, the one that names a page is worth keeping.

    The newer kind normally comes first. But if it puts nothing in the text, the page that
    the older one names would be missing in the note, and nothing would say so.
    """
    # Arrange: the older kind, which knows the page.
    page = {"url": "https://a.example/kites", "title": "Kites"}
    old = {"start_ix": 9, "end_ix": 14, "metadata": page}
    # Act
    block = _render("Kites fly【1†a】 high.", {"content_references": [ref], "citations": [old]})
    # Assert: the footnote stands where the mark was.
    assert block.text == f"Kites fly{_cite(0)} high."
    assert block.sources == (Source("https://a.example/kites", "Kites"),)


@pytest.mark.parametrize("length", [0, 1])
def test_a_reference_to_a_space_does_not_join_two_words(length: int) -> None:
    """A reference can say that it stands for a space, at a place where there is none.

    Its text was then searched for, and the first space of the reply was taken out.
    """
    # Arrange: the list of sources at the very end, where no character follows.
    text = "Kites fly high."
    ref = {"type": "sources_footnote", "matched_text": " ", "start_idx": len(text)}
    ref["end_idx"] = len(text) + length
    # Act and Assert: every space is still there.
    assert _render(text, {"content_references": [ref]}).text == text


def test_many_open_blocks_in_quotes_are_read_quickly() -> None:
    """Each open block in a quote is looked at only as far as its quote goes.

    If each one searched the rest of the reply for its end, twice as many would take four
    times as long.
    """
    # Arrange: 20,000 quotes with a block that is never closed. That many would take about
    # half a minute.
    text = "> ```py\n> x = 1\nwords\n" * 20_000
    # Act
    start = time.perf_counter()
    _render(text)
    # Assert
    assert time.perf_counter() - start < 5
