"""Web pictures: how they are found, saved and shown (all made up).

None of these tests goes online. They say themselves what the server would answer, use a
connection within this computer, or use ``_never``, which fails if anything is asked for.
Two mistakes matter most here. The only copy of a picture must never be lost, because its
address may have stopped working. And in any doubt it must stay missing, because a wrong
picture looks right in a note.
"""

from __future__ import annotations

import functools
import io
import itertools
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC
from http.client import HTTPMessage, HTTPResponse, IncompleteRead, InvalidURL
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

import pytest
from factory import ConversationBuilder, write_export

from convoviz import cli
from convoviz import pictures as pictures_module
from convoviz.chatgpt.citations import render_text
from convoviz.config import ConfigError, load_config
from convoviz.diagnostics import Diagnostics
from convoviz.load import load_export
from convoviz.pictures import (
    WebPictures,
    _received,
    _SameHost,
    download,
    is_picture_address,
)
from convoviz.render import RenderOptions
from convoviz.source import ExportSource
from convoviz.writer import Writer

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

# The start of a real picture of each kind, by which it is recognized, and some more bytes.
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 20
JPG = b"\xff\xd8\xff" + b"\0" * 20
# The id of every made-up chat, so that a saved chat with the same one belongs to it.
CHAT = "1a2b3c4d-0000-4000-8000-000000000001"
HOST = "https://images.openai.com/"
# The mark that ChatGPT puts where a list of pictures was. The "{}" is its content, here
# empty.
MARK = "\ue200image_group\ue202{}\ue201"
# How the two pictures of ``_older`` look as long as they are only links. Blue has a sign in
# its title that Markdown could take for the start of a formula.
PAGES = "- [Red](<https://a.example/red>)\n- [Blue $5](<https://b.example/blue>)"


def _picture(title: str, page: str, content: str, small: str | None = None) -> dict[str, Any]:
    """Make one picture as older replies have it.

    Args:
        title: Its title.
        page: The page it is from.
        content: The address of the picture itself.
        small: The address of a smaller copy, if there is one.

    Returns:
        What the export has for it.
    """
    result = {"url": page, "title": title, "content_url": content, "thumbnail_url": small}
    return {"image_result": result}


def _older(**position: Any) -> ConversationBuilder:
    """Make a chat with an older reply, whose pictures have addresses.

    The large picture of Blue is on its own site, and only the small copy is at OpenAI. So
    the address that is used shows whether the right one was chosen.

    Args:
        **position: Where the list belongs in the reply. Newer exports don't say it.

    Returns:
        The chat, to which a test can add something.
    """
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("show me")
    images = [
        _picture("Red", "https://a.example/red", f"{HOST}red"),
        _picture("Blue $5", "https://b.example/blue", "https://b.example/b.jpg", f"{HOST}blue"),
    ]
    ref = {"type": "image_group", "images": images, **position}
    text = f"Before.\n\n{MARK}\n\nAfter."
    builder.assistant(text, metadata={"content_references": [ref]})
    return builder


# A newer reply: for the first picture it has only a number, and for the second the words
# that were searched for. The "|" in them would end the cell of a table.
NEWER = """<box><title>Dogs</title>
A first dog, small and very lively, with a coat that needs a lot of brushing.
<AsyncImage ref="turn1image0"/>
<AsyncImage query="a | big dog"/></box>"""


def _newer() -> ConversationBuilder:
    """Make a chat with a newer reply, whose pictures can only come from a saved chat.

    Returns:
        The chat, with the reply that is in ``NEWER``.
    """
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("dogs")
    builder.assistant(NEWER)
    return builder


def _saved_chat(folder: Path, pictures: str) -> Path:
    """Save the chat of ``_newer`` as the browser extension would.

    Its reply is the same, except for the way in which the title and one word are written.

    Args:
        folder: Where the saved chats are.
        pictures: The Markdown at the end of the reply, with links to the two files or
            without.

    Returns:
        The folder, for the option that takes it.
    """
    chat = folder / "Dogs"
    (chat / "files").mkdir(parents=True)
    (chat / "files" / "web-image-01.jpg").write_bytes(JPG)
    (chat / "files" / "web-image-02.png").write_bytes(PNG)
    (chat / "Dogs.md").write_text(
        f'---\nconversation_id: "{CHAT}"\n---\n\n# Dogs\n\n## User · 2026-12-15 12:24\n\ndogs\n\n'
        "## ChatGPT · 2026-12-15 12:24\n\n### Dogs\n\nA first dog, small and very lively, with a **coat** "
        f"that needs a lot of brushing.\n\n{pictures}\n",
        encoding="utf-8",
    )
    return folder


def _write(
    tmp_path: Path, builder: ConversationBuilder, **options: Any
) -> tuple[str, list[str], Diagnostics]:
    """Convert a chat into a new or an existing archive.

    Args:
        tmp_path: The folder of the test, in which the archive is "out".
        builder: The chat.
        **options: What the user chose for web pictures, and what stands in for the server.

    Returns:
        The text of the note, the names of the pictures beside it, and what was reported.
    """
    tmp_path.mkdir(exist_ok=True)
    diagnostics = Diagnostics()
    source = ExportSource.open(write_export(tmp_path / "export.zip", [builder.build()]), tmp_path)
    export = load_export([source], Diagnostics())
    out = tmp_path / "out"
    pictures = WebPictures(diagnostics, **options)
    Writer(out, RenderOptions(timezone=UTC), diagnostics, pictures=pictures).write(export)
    (note,) = (out / "conversations").rglob("*.md")
    folder = note.parent / "web-pictures"
    saved = sorted(p.name for p in folder.iterdir()) if folder.exists() else []
    return note.read_text(encoding="utf-8"), saved, diagnostics


def _never(address: str) -> bytes:
    """Stand in for a server that must not be asked.

    Args:
        address: What was asked for, which is then the message of the error.

    Raises:
        AssertionError: Always. Unlike an ``OSError``, it doesn't count as a failed
            download, so it does end the test.
    """
    raise AssertionError(address)


def _answers(answers: dict[str, bytes | Exception]) -> Callable[[str], bytes]:
    """Stand in for the server.

    Args:
        answers: What it says to each address: a picture, or a problem to raise. Any other
            address is a mistake and ends the test.

    Returns:
        The function that is used instead of a download.
    """

    def fetch(address: str) -> bytes:
        """Give the prepared answer to one address.

        Args:
            address: What is asked for.

        Returns:
            The bytes of the answer.
        """
        answer = answers[address]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return fetch


def _gone(address: str) -> urllib.error.HTTPError:
    """Make the error for an address that no longer has a picture.

    Args:
        address: The address.

    Returns:
        What Python raises when a server says "not found".
    """
    return urllib.error.HTTPError(address, 404, "gone", HTTPMessage(), None)


def test_nothing_is_downloaded_unless_asked(tmp_path: Path) -> None:
    """Without the option, convoviz never goes online.

    It promises that, and the chats are private. The note has links to the pages instead,
    which were missing entirely in newer exports.
    """
    # Arrange and Act: a chat with two pictures that could be downloaded, and a server that
    # fails the test if it is asked.
    text, saved, diagnostics = _write(tmp_path, _older(), fetch=_never)
    # Assert: both links are there, and nothing was saved. Nothing counts as missing either,
    # since nobody asked for the pictures.
    assert PAGES.replace("$", "\\$") in text
    assert not saved
    assert not diagnostics.counters["missing_web_pictures"]


def test_older_pictures_are_downloaded_beside_the_note(tmp_path: Path) -> None:
    """With the option, each picture is where ChatGPT showed it, with a link to its page."""
    # Arrange: two kinds of pictures, whose addresses don't say which kind they are.
    fetch = _answers({f"{HOST}red": PNG, f"{HOST}blue": JPG})
    # Act
    text, saved, _ = _write(tmp_path, _older(), online=True, fetch=fetch)
    # Assert: the names come from the titles, and the endings from the content of the files.
    assert [name.split(" (")[0] for name in saved] == ["Blue $5", "Red"]
    assert [name[-4:] for name in saved] == [".jpg", ".png"]
    # Assert: the picture and the link below it. The brackets in the file's name are written
    # so that they can't end the link.
    assert "![Red](web-pictures/Red%20%281a2b3c4d-" in text
    assert "*[Red](<https://a.example/red>)*" in text
    # Assert: both are between the two sentences of the reply, in their order.
    assert (
        text.index("Before.") < text.index("![Red]") < text.index("![Blue") < text.index("After.")
    )


def test_a_list_that_says_where_it_belongs_is_put_there(tmp_path: Path) -> None:
    """Exports that say where the list belongs and those that don't give the same note."""
    # Arrange and Act: the same chat without a place and with one.
    plain = _write(tmp_path / "a", _older())[0]
    # Assert: no difference. The two take separate ways in the code, and only the first of
    # them had been broken.
    assert _write(tmp_path / "b", _older(matched_text=MARK))[0] == plain


def test_picture_lists_without_a_place_are_taken_in_order() -> None:
    """Lists without a place are given to the marks in the reply, one after the other.

    The marks have no name. That the first belongs to the first is only known because there
    are as many marks as lists.
    """

    def ref(name: str) -> dict[str, Any]:
        """Make a list with one picture.

        Args:
            name: Its title and the name of its site.

        Returns:
            What the export has for it.
        """
        return {"type": "image_v2", "images": [{"title": name, "url": f"https://{name}.example"}]}

    # Arrange: marks of both kinds, a short one and a long one, which must be counted
    # together.
    short = "\ue200i\ue202turn0image0\ue201"
    meta = {"content_references": [ref("one"), ref("two")]}
    # Act: two marks for two lists.
    both = render_text(f"{short}First.\n\n{MARK}\n\nSecond.", meta, Diagnostics())
    # Assert: each list is where its mark was.
    assert both.text.strip() == (
        "- [one](<https://one.example>)\n\nFirst.\n\n- [two](<https://two.example>)\n\nSecond."
    )
    # Act and Assert: with one mark for two lists, nothing says which list it means. So
    # neither is shown, and the mark is gone all the same.
    assert render_text(f"{short}First.", meta, Diagnostics()).text.strip() == "First."


def test_a_picture_stays_when_its_address_stops_working(tmp_path: Path) -> None:
    """A picture that was saved once is there for good.

    Its address can stop working at any time. A later run must neither ask for it again nor
    remove it.
    """
    # Arrange: a first run that downloads both.
    fetch = _answers({f"{HOST}red": PNG, f"{HOST}blue": JPG})
    first = _write(tmp_path, _older(), online=True, fetch=fetch)
    # Act and Assert: the same note and files with the option, without asking the server.
    assert _write(tmp_path, _older(), online=True, fetch=_never)[:2] == first[:2]
    # Act and Assert: the same without the option. It decides about downloads, not about
    # what is already there.
    assert _write(tmp_path, _older(), fetch=_never)[:2] == first[:2]


# Arrange: an address that is gone, and three answers that are no picture although the
# server said that all is well: a web page, a drawing, which could run something, and
# nothing at all.
@pytest.mark.parametrize("bad", [_gone("x"), b"<html>no</html>", b"<svg></svg>", b""])
def test_a_picture_that_cannot_be_had_stays_a_link(tmp_path: Path, bad: bytes | Exception) -> None:
    """What can't be had stays a link, and doesn't cost anything else.

    An error page saved as a picture would be shown as a broken one.
    """
    # Arrange: one of the two pictures is fine, so that only the other one may be affected.
    fetch = _answers({f"{HOST}red": PNG, f"{HOST}blue": bad})
    # Act
    text, saved, diagnostics = _write(tmp_path, _older(), online=True, fetch=fetch)
    # Assert: one file, and in place of the other picture the link to its page. It is
    # counted as missing, but isn't an error.
    assert len(saved) == 1
    assert "\n- [Blue \\$5](<https://b.example/blue>)\n" in text
    assert diagnostics.counters["missing_web_pictures"] == 1
    assert not diagnostics.errors


def test_it_stops_trying_without_a_connection(tmp_path: Path) -> None:
    """Without a connection, every attempt only costs time.

    There can be over a thousand pictures, and each one may take many seconds to fail.
    """
    # Arrange: a network that fails each time and counts how often it was used.
    calls: list[str] = []

    def fetch(address: str) -> bytes:
        """Fail for any address as Python does without a network, and note that it was asked."""
        calls.append(address)
        raise OSError("no network")

    # Arrange: one set of pictures for all chats, as in a real run, since the failures of
    # all of them count together.
    diagnostics = Diagnostics()
    pictures = WebPictures(diagnostics, online=True, fetch=fetch)
    source = ExportSource.open(write_export(tmp_path / "e.zip", [_older().build()]), tmp_path)
    (conversation,) = load_export([source], Diagnostics()).conversations
    # Act: ask for the two pictures of ten chats.
    for _ in range(10):
        assert list(pictures.files(conversation, [tmp_path])) == []
    # Assert: it stopped after six, and said so once and not for every picture.
    assert len(calls) == 6
    assert len(diagnostics.warnings) == 1


# Arrange: addresses that a careless comparison would accept, as they have the right name
# somewhere in them, one that can't even be read, one of a file on this computer, and none
# at all.
@pytest.mark.parametrize(
    "address",
    [
        "http://images.openai.com/a",
        "https://images.openai.com.example.com/a",
        "https://images.openai.com@example.com/a",
        "https://user@images.openai.com/a",
        "https://images.openai.com:8443/a",
        "https://example.com/images.openai.com",
        "https://[images.openai.com/a",
        "file:///etc/passwd",
        "",
    ],
)
def test_only_the_picture_host_is_contacted(address: str) -> None:
    """Only OpenAI's picture server is ever asked, also if it sends us somewhere else.

    The addresses are part of an export, so anything can be in them. Any other site would
    learn that somebody has this chat.
    """
    # Act and Assert: the address is refused, both by the check and by the function that
    # would ask.
    assert not is_picture_address(address)
    with pytest.raises(OSError, match="picture host"):
        download(address)
    # Act and Assert: it is refused as well if the right server names it as the new address.
    # Checking only the first address would miss that.
    request = urllib.request.Request(f"{HOST}a")  # noqa: S310 - never opened
    answer = io.BytesIO()
    assert _SameHost().redirect_request(request, answer, 302, "", HTTPMessage(), address) is None


def test_newer_pictures_come_from_a_saved_chat(tmp_path: Path) -> None:
    """The export has no address for newer pictures, but a saved chat has the files.

    The two versions are not written alike: one has tags, and the other Markdown.
    """
    # Arrange: a title with brackets that have a backslash, over which the search for links
    # must not stumble.
    links = "![One \\[1\\]](files/web-image-01.jpg)\n\n![Two](files/web-image-02.png)"
    chats = _saved_chat(tmp_path / "chats", links)
    # Act: convert the chat with the folder of saved chats, and without a network.
    text, saved, diagnostics = _write(tmp_path, _newer(), saved_chats=chats, fetch=_never)
    # Assert: both are saved, in their order, and nothing says any more that a picture was
    # here.
    assert [name.split(" (")[0] for name in saved] == ["Picture", "a big dog"]
    assert text.index("![Picture](web-pictures/") < text.index("![a \\| big dog](web-pictures/")
    assert "was here" not in text
    assert diagnostics.counters["web_pictures"] == 2


# Arrange: no picture in the saved chat, fewer than in the reply, and one whose path leads
# out of the folder.
@pytest.mark.parametrize(
    "links",
    [
        "",
        "![One](files/web-image-01.jpg)",
        "![One](files/web-image-01.jpg)\n\n![Two](files/../../web-image-02.png)",
    ],
)
def test_a_saved_chat_that_does_not_match_is_not_used(tmp_path: Path, links: str) -> None:
    """If the two versions don't have the same pictures, none is used.

    With one picture for two places, it could be either. And a path in a saved chat must not
    be able to fetch other files of the user.
    """
    # Arrange and Act: the chat of the test above, with other links.
    chats = _saved_chat(tmp_path / "chats", links)
    # A picture outside the chat's folder, to which the path in the third case leads.
    (tmp_path / "chats" / "web-image-02.png").write_bytes(PNG)
    text, saved, _ = _write(tmp_path, _newer(), saved_chats=chats)
    # Assert: no file, and both places are named in words.
    assert not saved
    assert "*(A picture from the web was here.)*" in text
    assert "*(A picture from the web was here: a \\| big dog.)*" in text


# ------------------------------------------------------------ keeping what is saved

# What the server says if all is well with the pictures of ``_older``.
BOTH: dict[str, bytes | Exception] = {f"{HOST}red": PNG, f"{HOST}blue": JPG}


def _run(tmp_path: Path, builder: ConversationBuilder, **options: Any) -> tuple[Path, Diagnostics]:
    """Convert a chat, and return the archive for a closer look.

    Args:
        tmp_path: The folder of the test, in which the archive is "out".
        builder: The chat.
        **options: What the user chose for web pictures. "layout" is taken out for the
            writer.

    Returns:
        The root of the archive, and what was reported.
    """
    layout = options.pop("layout", "year")
    tmp_path.mkdir(exist_ok=True)
    diagnostics = Diagnostics()
    source = ExportSource.open(write_export(tmp_path / "e.zip", [builder.build()]), tmp_path)
    pictures = WebPictures(diagnostics, **options)
    writer = Writer(
        tmp_path / "out",
        RenderOptions(timezone=UTC),
        diagnostics,
        layout=layout,
        pictures=pictures,
    )
    writer.write(load_export([source], Diagnostics()))
    return tmp_path / "out", diagnostics


def _saved(out: Path) -> list[Path]:
    """Find every saved web picture in the archive.

    Args:
        out: The root of the archive.

    Returns:
        Their paths in a fixed order.
    """
    return sorted(out.rglob("web-pictures/*"))


def test_pictures_follow_a_note_to_another_folder(tmp_path: Path) -> None:
    """When a note moves, its pictures go along, also without a network.

    Convoviz once looked only in the new folder, found nothing there, and then removed the
    old files. With an address that no longer works, they were lost.
    """
    # Arrange: two saved pictures, one of which the user then edited. An edited one can't be
    # recognized by its content.
    out, _ = _run(tmp_path, _older(), online=True, fetch=_answers(BOTH))
    red = next(p for p in _saved(out) if p.name.startswith("Red"))
    edited = PNG + b"edited by the user"
    red.write_bytes(edited)
    # Act: once with nothing changed, to see that this does no harm, and once with another
    # layout, which moves the note.
    _run(tmp_path, _older(), fetch=_never)
    _run(tmp_path, _older(), layout="month", fetch=_never)
    # Assert: both are beside the note, the edited one as the user left it.
    (note,) = (out / "conversations").rglob("*.md")
    beside = {p.name: p.read_bytes() for p in (note.parent / "web-pictures").iterdir()}
    assert sorted(beside.values()) == sorted([edited, JPG])
    # Assert: the old place still has it too, although it was copied.
    assert red.read_bytes() == edited
    assert "![Red](web-pictures/" in note.read_text(encoding="utf-8")

    # Act: the user moves the note, and then convoviz runs again.
    (out / "mine").mkdir()
    note = note.rename(out / "mine" / note.name)
    _run(tmp_path, _older(), layout="month", fetch=_never)
    # Assert: the pictures are beside it there, too.
    assert len(list((out / "mine" / "web-pictures").iterdir())) == 2


# Arrange: three ways in which a download can fail: it breaks off, its address has something
# forbidden in it, or no answer comes in time.
@pytest.mark.parametrize("problem", [IncompleteRead(b""), InvalidURL("x"), TimeoutError()])
def test_a_failed_download_does_not_stop_the_run(tmp_path: Path, problem: Exception) -> None:
    """One bad address must not cost the notes after it.

    Two of these errors were not expected. The run stopped, and the index was never written.
    """
    # Arrange and Act: the first picture fails, and the second is fine.
    fetch = _answers({f"{HOST}red": problem, f"{HOST}blue": JPG})
    out, _ = _run(tmp_path, _older(), online=True, fetch=fetch)
    # Assert: the second was saved, and the run got to its end, where the index is written.
    assert len(_saved(out)) == 1
    assert (out / "index.md").exists()


def test_a_picture_that_cannot_be_written_does_not_cost_the_note(tmp_path: Path) -> None:
    """If the pictures can't be saved, the note is written all the same.

    They were once written after the text of the note was made, with links to them in it. An
    error there cost the whole note.
    """
    # Arrange: a file with the name of the folder that is needed.
    out, _ = _run(tmp_path, _older())
    (note,) = (out / "conversations").rglob("*.md")
    (note.parent / "web-pictures").write_text("a file of the user", encoding="utf-8")
    # Act
    _, diagnostics = _run(tmp_path, _older(), online=True, fetch=_answers(BOTH))
    # Assert: the note still has its links, and there is one warning for each picture.
    assert "- [Red](<https://a.example/red>)" in note.read_text(encoding="utf-8")
    assert len(diagnostics.warnings) == 2
    assert not diagnostics.errors


def test_a_list_inside_a_longer_one_is_not_confused_with_it(tmp_path: Path) -> None:
    """A list that is the start of a longer one once was found inside it.

    Lists were searched for by their words then, and the text was replaced twice at one
    place. Each list now remembers its own place.
    """
    # Arrange: Red alone, Red and Blue, and Red alone again. So the short list stands both
    # before and after the longer one.
    red = _picture("Red", "https://a.example/red", f"{HOST}red")
    blue = _picture("Blue", "https://b.example/blue", f"{HOST}blue")
    refs = [{"type": "image_group", "images": images} for images in ([red], [red, blue], [red])]
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("x")
    text = f"One.\n\n{MARK}\n\nTwo.\n\n{MARK}\n\nThree.\n\n{MARK}\n\nFour."
    builder.assistant(text, metadata={"content_references": refs})
    # Act
    out, _ = _run(tmp_path, builder, online=True, fetch=_answers(BOTH))
    # Assert: everything after "One.", with the paths left out. Each list is whole, and at
    # its own place.
    (note,) = (out / "conversations").rglob("*.md")
    body = re.sub(r"\(web-pictures/[^)]*\)", "()", note.read_text(encoding="utf-8"))
    red_shown, blue_shown = (
        f"![{name}]()\n\n*[{name}](<https://{host}.example/{name.lower()}>)*"
        for name, host in (("Red", "a"), ("Blue", "b"))
    )
    assert body.split("One.")[1].strip() == (
        f"{red_shown}\n\nTwo.\n\n{red_shown}\n\n{blue_shown}\n\nThree.\n\n{red_shown}\n\nFour."
    )


def _one(title: str, *, picture: bool = True) -> ConversationBuilder:
    """Make a chat with one picture, which can change from one export to the next.

    Args:
        title: The title of the picture.
        picture: Whether the export has the picture. Its mark is in the reply in any case.

    Returns:
        The chat.
    """
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("show me")
    images = [_picture(title, "https://a.example/red", f"{HOST}red")]
    refs = [{"type": "image_group", "images": images}] if picture else []
    builder.assistant(f"Before.\n\n{MARK}\n\nAfter.", metadata={"content_references": refs})
    return builder


def test_a_picture_that_the_export_no_longer_has_is_kept(tmp_path: Path) -> None:
    """An export can lack a picture that an earlier one had.

    A drawing or document that a note no longer needs is removed at the end of a run, unless
    the user changed it. A picture isn't, because it may be the only copy.
    """
    # Arrange: a saved picture.
    out, _ = _run(tmp_path, _one("Red"), online=True, fetch=_answers(BOTH))
    (red,) = _saved(out)
    # Act: an export without it.
    _run(tmp_path, _one("Red", picture=False), fetch=_never)
    # Assert: the file is still there, although nothing shows it.
    assert red.read_bytes() == PNG

    # Act and Assert: a later export has it again. It is shown, and the server isn't asked.
    _run(tmp_path, _one("Red"), fetch=_never)
    (note,) = (out / "conversations").rglob("*.md")
    assert "![Red](web-pictures/" in note.read_text(encoding="utf-8")


def test_a_picture_with_a_new_title_is_not_lost(tmp_path: Path) -> None:
    """The title is a part of the file's name, and can change from one export to the next.

    The file with the old title was taken for a leftover, and deleted before anything had
    taken its place.
    """
    # Arrange: a picture that was saved as "Red".
    out, _ = _run(tmp_path, _one("Red"), online=True, fetch=_answers(BOTH))
    # Act: the same picture with another title, and no network.
    _run(tmp_path, _one("Crimson"), fetch=_never)
    # Assert: one file with the new name and the old content, and the note links to it.
    (picture,) = _saved(out)
    assert picture.name.startswith("Crimson (")
    assert picture.read_bytes() == PNG
    (note,) = (out / "conversations").rglob("*.md")
    assert "![Crimson](web-pictures/Crimson" in note.read_text(encoding="utf-8")


def test_a_damaged_file_does_not_hide_a_good_copy(tmp_path: Path) -> None:
    """A file with the right name can still be no picture.

    One in the new folder was preferred to the good copy in the old one, just because it was
    found first.
    """
    # Arrange: a good picture beside the note, and a damaged file of the same name in the
    # folder to which the note is going to move.
    out, _ = _run(tmp_path, _one("Red"), online=True, fetch=_answers(BOTH))
    (good,) = _saved(out)
    damaged = out / "conversations" / "2026" / "01" / "web-pictures" / good.name
    damaged.parent.mkdir(parents=True)
    damaged.write_bytes(b"damaged")
    # Act: move it by using the other layout.
    _run(tmp_path, _one("Red"), layout="month", fetch=_never)
    # Assert: the damaged file is untouched, since it may be the user's, and the good
    # picture is still in the archive.
    assert damaged.read_bytes() == b"damaged"
    assert PNG in [path.read_bytes() for path in _saved(out)]
    # Assert: the link in the note leads to the good one, whatever name it had to take.
    (note,) = (out / "conversations").rglob("*.md")
    (name,) = re.findall(r"!\[Red\]\(([^)]*)\)", note.read_text(encoding="utf-8"))
    assert (note.parent / unquote(name)).read_bytes() == PNG


def test_an_edited_note_keeps_its_pictures(tmp_path: Path) -> None:
    """A note that the user edited stays, and so do its pictures.

    They have code of their own, so the same test for drawings doesn't cover them.
    """
    # Arrange: a note with a picture, which the user then changed.
    out, _ = _run(tmp_path, _one("Red"), online=True, fetch=_answers(BOTH))
    (note,) = (out / "conversations").rglob("*.md")
    note.write_text(note.read_text(encoding="utf-8") + "mine\n", encoding="utf-8")
    pictures = _saved(out)
    # Act: another layout, which would move both.
    _run(tmp_path, _one("Red"), layout="month", fetch=_never)
    # Assert: neither of them was moved, copied or deleted. A copy in the new folder would
    # belong to no note.
    assert note.exists()
    assert _saved(out) == pictures


# ------------------------------------------------------------ where a picture goes


def test_a_list_like_the_pictures_in_code_is_left_alone(tmp_path: Path) -> None:
    """A list of links in a code example is no place for a picture.

    The list was once searched for by its words, and the first match was taken. Here that is
    the example.
    """
    # Arrange: the very line that stands for the picture, as code before the real place.
    code = "```markdown\n- [Red](<https://a.example/red>)\n```"
    ref = {
        "type": "image_group",
        "images": [_picture("Red", "https://a.example/red", f"{HOST}red")],
    }
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("x")
    builder.assistant(
        f"{code}\n\nThe picture:\n\n{MARK}\n\nEnd.", metadata={"content_references": [ref]}
    )
    # Act
    text = _write(tmp_path, builder, online=True, fetch=_answers(BOTH))[0]
    # Assert: the code is unchanged, and the picture is where its mark was.
    assert code in text
    assert text.index(code) < text.index("The picture:") < text.index("![Red](web-pictures/")


def test_lists_that_look_the_same_keep_their_own_pictures(tmp_path: Path) -> None:
    """Two lists can have the same words, and still have different pictures.

    Searching for the words can only find the first place, for both.
    """
    # Arrange: two pictures with one title and one page. The export gives them in the wrong
    # order, so their order can't say which is which. Their positions and marks do. Their
    # last byte tells them apart.
    marks = ["\ue200image_group\ue202{1}\ue201", "\ue200image_group\ue202{2}\ue201"]
    text = f"One.\n\n{marks[0]}\n\nTwo.\n\n{marks[1]}\n\nEnd."
    refs = [
        {
            "type": "image_group",
            "images": [_picture("Lake", "https://a.example/lake", f"{HOST}{name}")],
            "start_idx": text.index(mark),
            "end_idx": text.index(mark) + len(mark),
            "matched_text": mark,
        }
        for name, mark in zip(("first", "second"), marks, strict=True)
    ]
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("x")
    builder.assistant(text, metadata={"content_references": refs[::-1]})  # not in their order
    fetch = _answers({f"{HOST}first": PNG + b"1", f"{HOST}second": PNG + b"2"})
    # Act
    out, _ = _run(tmp_path, builder, online=True, fetch=fetch)
    # Assert: the first link leads to the first picture.
    (note,) = (out / "conversations").rglob("*.md")
    shown = re.findall(r"!\[Lake\]\(([^)]*)\)", note.read_text(encoding="utf-8"))
    assert [(note.parent / unquote(name)).read_bytes()[-1:] for name in shown] == [b"1", b"2"]


# ------------------------------------------------------------ how a picture comes in


def _received_from(parts: Iterable[bytes], seconds: float) -> bytes:
    """Read an answer that comes in as ``parts``, in at most ``seconds``.

    A real connection within this computer is used, since the time limit is about how data
    arrives there. A made-up answer would come all at once.

    Args:
        parts: What the server sends, with a short wait after each.
        seconds: How long it may take altogether.

    Returns:
        What was received.
    """
    here, there = socket.socketpair()

    def send() -> None:
        """Send the parts, until all are sent or nobody reads any more.

        It runs beside the reading, as a server would. It is normal that nobody reads any
        more: the time limit ends the reading early.
        """
        with there:
            for part in parts:
                try:
                    there.sendall(part)
                except OSError:  # nobody reads any more
                    return
                time.sleep(0.01)

    sender = threading.Thread(target=send)
    with here:
        sender.start()
        response = HTTPResponse(here)
        response.begin()
        with response:
            try:
                return _received(response, time.monotonic() + seconds)
            finally:
                here.close()
                response.close()
                sender.join()


# The start of an answer, with a place for how many bytes it says will follow.
_HEAD = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"


def test_a_whole_picture_is_received() -> None:
    """The time limit and the check for the length must not harm a good answer."""
    # Act and Assert: a picture in two parts is put together.
    assert _received_from([_HEAD % 6, b"abc", b"def"], 10) == b"abcdef"
    # Act and Assert: a server doesn't have to say the length. Then the end of the
    # connection is the end of the picture.
    assert _received_from([b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n", b"abc"], 10) == b"abc"


def test_a_picture_that_comes_in_too_slowly_is_given_up() -> None:
    """A server that sends a little now and then must not hold up the run for hours.

    The limit once started again with each bit of data. Here there is always more to come, a
    hundredth of a second later.
    """
    # Act: far more than fits into the time, one byte after the other. Waiting for all of it
    # would take over 20 seconds.
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        _received_from(itertools.chain([_HEAD % 100_000], itertools.repeat(b"x", 2_000)), 0.2)
    # Assert: it was given up long before the end.
    assert time.monotonic() - start < 10


def test_half_a_picture_is_refused() -> None:
    """Half a picture would be saved for good, since a saved one is never replaced.

    Python doesn't complain here by itself, because the data is read in pieces.
    """
    # Act and Assert: six bytes were announced, and three came.
    with pytest.raises(OSError, match="cut off"):
        _received_from([_HEAD % 6, b"abc"], 10)


def test_pictures_are_not_all_in_memory_at_once(tmp_path: Path) -> None:
    """A chat can have a hundred large pictures, which together may not fit into the memory.

    They were once all fetched before the first was saved.
    """
    # Arrange: 30 pictures in one reply.
    images = [_picture(f"P{n}", f"https://a.example/{n}", f"{HOST}{n}") for n in range(30)]
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("x")
    refs = [{"type": "image_group", "images": images}]
    builder.assistant(MARK, metadata={"content_references": refs})
    # Arrange: at each request, note how many were asked for and are not on the disk yet.
    ahead: list[int] = []
    fetched = itertools.count(1)

    def fetch(_: str) -> bytes:
        """Answer, and note how many pictures are on their way or in memory.

        Args:
            _: The address, which doesn't matter.

        Returns:
            The same picture each time.
        """
        ahead.append(next(fetched) - len(_saved(tmp_path / "out")))
        return PNG

    # Act
    out, _ = _run(tmp_path, builder, online=True, fetch=fetch)
    # Assert: all are there, and there was never more than a group of six ahead. The limit
    # leaves room for one more, and is far from 30.
    assert len(_saved(out)) == 30
    assert max(ahead) <= 7


# ------------------------------------------------------------ which picture is which

# Two paragraphs that are long enough to tell a reply by, and a file that comes with a
# prompt.
TERRIERS = "The first paragraph is about small terriers and it is long enough."
MASTIFFS = "The second paragraph is about large mastiffs and it is long enough."
A_PDF = {"id": "file-1", "name": "a.pdf", "mime_type": "application/pdf"}


def _dogs(*replies: str, branches: bool = False) -> ConversationBuilder:
    """Make a chat about dogs, with one or more replies.

    Args:
        *replies: The replies.
        branches: Whether each of them is another answer to the same prompt. Otherwise they
            are messages that follow each other.

    Returns:
        The chat.
    """
    builder = ConversationBuilder(conversation_id=CHAT)
    prompt = builder.user("dogs")
    for reply in replies:
        builder.assistant(reply, **({"parent": prompt} if branches else {}))
    return builder


def _chat_with(folder: Path, reply: str, prompt: str = "dogs") -> Path:
    """Save a chat with one reply as the browser extension would.

    There are always four files, which can be told apart by their last byte. The reply
    decides which of them it shows.

    Args:
        folder: Where the saved chats are.
        reply: The Markdown of the reply.
        prompt: The prompt before it.

    Returns:
        The folder.
    """
    (folder / "files").mkdir(parents=True)
    for number in range(1, 5):
        (folder / "files" / f"web-image-0{number}.jpg").write_bytes(JPG + str(number).encode())
    (folder / "Chat.md").write_text(
        f"---\nconversation_id: {CHAT}\n---\n\n## User · 2026-12-15 12:24\n\n{prompt}\n\n"
        f"## ChatGPT · 2026-12-15 12:24\n\n{reply}\n",
        encoding="utf-8",
    )
    return folder


def _shown(tmp_path: Path, builder: ConversationBuilder, saved: str) -> dict[str, str]:
    """Find out which saved picture a note shows under which name.

    Args:
        tmp_path: The folder of the test.
        builder: The chat as the export has it.
        saved: The reply in the saved chat.

    Returns:
        The number of the picture, by the words that stand for it in the export.
    """
    out, _ = _run(tmp_path, builder, saved_chats=_chat_with(tmp_path / "chats", saved))
    return {p.name.split(" (")[0]: p.read_bytes()[-1:].decode() for p in _saved(out)}


def _image(number: int) -> str:
    """Write the link to one of the four pictures of ``_chat_with``.

    Args:
        number: Which one, from 1.

    Returns:
        The Markdown.
    """
    return f"![x](files/web-image-0{number}.jpg)"


def test_two_messages_of_one_reply_with_a_picture_missing(tmp_path: Path) -> None:
    """One picture for two places, and nothing says which of them it belongs to.

    What looks like one reply can be two messages in the export. Each of them by itself
    would seem to fit.
    """
    # Arrange: two messages with a picture each, and a saved chat that has one picture, at
    # the end.
    builder = _dogs(
        f'{TERRIERS}\n\n<AsyncImage query="terrier"/>',
        f'{MASTIFFS}\n\n<AsyncImage query="mastiff"/>',
    )
    # The picture there can be the mastiff, or one that the exporter couldn't place.
    saved = f"{TERRIERS}\n\n{MASTIFFS}\n\n{_image(1)}"
    # Act and Assert: none is used.
    assert _shown(tmp_path, builder, saved) == {}


def test_a_picture_that_was_not_saved_keeps_its_place(tmp_path: Path) -> None:
    """If a picture couldn't be saved, the others must not move up into its place.

    They once did, and a paragraph about terriers showed a mastiff.
    """
    # Arrange: the extension wrote words in place of the first picture.
    builder = _dogs(
        f'{TERRIERS}\n\n<AsyncImage query="terrier"/>\n\n{MASTIFFS}\n\n'
        '<AsyncImage query="mastiff"/>\n\nBoth are dogs.'
    )
    saved = f"{TERRIERS}\n\n*[A terrier]*\n\n{MASTIFFS}\n\n{_image(2)}\n\nBoth are dogs."
    # Act and Assert: the mastiff is at its place, and the terrier is missing.
    assert _shown(tmp_path, builder, saved) == {"mastiff": "2"}


# Arrange: what the extension adds behind a paragraph: one link to a source, whose address
# has brackets in it, two links in one pair of brackets, and a link to a drawing.
@pytest.mark.parametrize(
    "added",
    [
        " ([Dog](https://a.example/Dog_(animal)))",
        " ([Dog](https://a.example/Dog_(animal)), [Cat](https://a.example/cat))",
        "\n\n[Diagram 1](files/diagram-01.svg.txt)",
    ],
)
def test_what_the_exporter_adds_may_be_missing(tmp_path: Path, added: str) -> None:
    """What the extension is known to add doesn't make it another reply.

    Without this, a reply with sources would never get its pictures.
    """
    # Arrange: the export has none of the additions.
    builder = _dogs(f'{TERRIERS}\n\n<AsyncImage query="A"/>\n\n{MASTIFFS}')
    saved = f"{TERRIERS}{added}\n\n{_image(1)}\n\n{MASTIFFS}"
    # Act and Assert: the picture is found.
    assert _shown(tmp_path, builder, saved) == {"A": "1"}


def test_the_last_reply_of_a_note_in_a_vault_is_found(tmp_path: Path) -> None:
    """Below the last reply there can be notes that the user wrote.

    The extension keeps them when it saves the chat again. They are no part of the reply.
    """
    # Arrange: the reply has a heading of its own, so a heading can't be what ends it.
    builder = _dogs(f'{TERRIERS}\n\n## Size\n\n<AsyncImage query="A"/>\n\n{MASTIFFS}')
    own = "## My notes\n\n%% ai-chat-exporter:keep What is below stays. %%\n\nI like dogs."
    saved = f"{TERRIERS}\n\n## Size\n\n{_image(1)}\n\n{MASTIFFS}\n\n{own}"
    # Act and Assert: the picture is found, so the user's notes were not compared.
    assert _shown(tmp_path, builder, saved) == {"A": "1"}


def test_versions_that_can_be_read_in_too_many_ways_are_not_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two versions with many optional parts can be compared in very many ways.

    The comparison has to give up at some point, and then there must be no picture. The
    first way that was found might be the wrong one.
    """
    # Arrange: a pair of versions that would fit, and a limit so low that even this one
    # reaches it.
    builder = _dogs(f'{TERRIERS}\n\n<AsyncImage query="A"/>\n\n{MASTIFFS}')
    saved = f"{TERRIERS}\n\n{_image(1)}\n\n{MASTIFFS}"
    monkeypatch.setattr(pictures_module, "_MAX_STATES", 2)
    # Act and Assert: nothing is taken.
    assert _shown(tmp_path, builder, saved) == {}


def test_the_name_of_a_picture_has_no_trace_of_what_was_set_aside(tmp_path: Path) -> None:
    """Inline code in the words for a picture is set aside like any other.

    These words become the name of a file, so the mark that stands in for the code would be
    in it.
    """
    # Arrange: a picture with a word of code in its description.
    builder = _dogs(f'{TERRIERS}\n\n<AsyncImage query="a `b` dog"/>')
    saved = _chat_with(tmp_path / "chats", f"{TERRIERS}\n\n{_image(1)}")
    # Act: take it from a saved chat.
    out, _ = _run(tmp_path, builder, saved_chats=saved)
    # Assert: the name of the file has the word, and so has the note.
    (picture,) = _saved(out)
    assert picture.name.startswith("a `b` dog (")
    (note,) = (out / "conversations").rglob("*.md")
    assert re.search(r"!\[a \\?`b\\?` dog\]\(", note.read_text(encoding="utf-8"))


def test_a_group_takes_all_the_pictures_where_it_was(tmp_path: Path) -> None:
    """A group can have more pictures than the reply says.

    It has only the words that were searched for. All pictures at its place are its own, and
    none of them may be given to the next one.
    """
    # Arrange: a group that is followed by a single picture, which wasn't saved.
    builder = _dogs(
        f'{TERRIERS}\n\n<AsyncImageGroup query={{["terrier"]}}/>\n\n{MASTIFFS}\n\n'
        '<AsyncImage query="mastiff"/>'
    )
    saved = f"{TERRIERS}\n\n{_image(1)}\n{_image(2)}\n\n{MASTIFFS}"
    # Act
    out, _ = _run(tmp_path, builder, saved_chats=_chat_with(tmp_path / "chats", saved))
    # Assert: both pictures are there, under the name of the group and at its place, and the
    # mastiff is missing.
    assert [p.read_bytes()[-1:] for p in _saved(out)] in ([b"1", b"2"], [b"2", b"1"])
    (note,) = (out / "conversations").rglob("*.md")
    text = note.read_text(encoding="utf-8")
    assert text.index("small terriers") < text.index("![terrier]") < text.index("large mastiffs")
    assert text.count("![terrier]") == 2
    assert "*(A picture from the web was here: mastiff.)*" in text


def test_a_regenerated_reply_gets_no_picture_of_the_other(tmp_path: Path) -> None:
    """A reply that was made again starts with the same words, but has its own pictures."""
    # Arrange: two answers to one prompt that differ in one short sentence. The saved chat
    # has only the second.
    builder = _dogs(
        f'{TERRIERS}\n\nIt barks.\n\n<AsyncImage query="A"/>',
        f'{TERRIERS}\n\nIt sleeps.\n\n<AsyncImage query="B"/>',
        branches=True,
    )
    # Act and Assert: only the second gets the picture.
    assert _shown(tmp_path, builder, f"{TERRIERS}\n\nIt sleeps.\n\n{_image(1)}") == {"B": "1"}


def test_the_same_words_twice_leave_a_doubt(tmp_path: Path) -> None:
    """If two replies fit equally well, nothing says which of them was saved.

    Taking the first one would be right only half of the time.
    """
    # Arrange: two answers that have the same words, and only different pictures.
    reply = f'{TERRIERS}\n\n<AsyncImage query="A"/>'
    builder = _dogs(reply, reply.replace('"A"', '"B"'), branches=True)
    # Act and Assert: neither gets one.
    assert _shown(tmp_path, builder, f"{TERRIERS}\n\n{_image(1)}") == {}


def test_long_descriptions_and_drawings_do_not_get_in_the_way(tmp_path: Path) -> None:
    """Convoviz's own words about a missing picture are not in the saved chat.

    The comparison once took the longest lines of a reply, and with a long description these
    were such words.
    """
    # Arrange: two long descriptions, and a drawing in the saved chat that is no picture
    # from the web.
    builder = _dogs(
        f'{TERRIERS}\n\n<AsyncImage query="a small brown terrier that runs outside all day"/>\n'
        '<AsyncImage query="a large grey mastiff that sleeps inside all day"/>'
    )
    saved = f"![Diagram 1](files/diagram-01.png)\n\n{TERRIERS}\n\n{_image(1)}\n\n{_image(2)}"
    # Act
    shown = _shown(tmp_path, builder, saved)
    # Assert: both are found, in their order, and the drawing was not counted as one.
    assert {name.split()[1]: number for name, number in shown.items()} == {
        "small": "1",
        "large": "2",
    }


def test_a_note_of_convoviz_is_not_a_saved_chat(tmp_path: Path) -> None:
    """Both kinds of notes have the id of the chat in them.

    If they are in one folder, the newest was used. That was convoviz's own, which has no
    pictures.
    """
    # Arrange: the saved chat is made older than the note that convoviz writes next.
    builder = _dogs(f'{TERRIERS}\n\n<AsyncImage query="A"/>')
    _chat_with(tmp_path / "chats", f"{TERRIERS}\n\n{_image(1)}")
    os.utime(tmp_path / "chats" / "Chat.md", (1, 1))
    _run(tmp_path, builder)
    # Act: search in the folder that has both of them.
    out, _ = _run(tmp_path, builder, saved_chats=tmp_path)
    # Assert: the picture came from the saved chat.
    assert len(_saved(out)) == 1


def test_a_chat_with_many_pictures_stops_early_without_a_connection(tmp_path: Path) -> None:
    """The failures have to be counted within a chat too, not only after it.

    A chat with 200 pictures once made 200 useless attempts.
    """
    # Arrange: a network that fails each time and counts how often it was used.
    calls: list[str] = []

    def fetch(address: str) -> bytes:
        """Fail for any address as Python does without a network, and note that it was asked."""
        calls.append(address)
        raise OSError("no network")

    # Arrange: one chat with 200 pictures.
    images = [_picture(f"P{n}", f"https://a.example/{n}", f"{HOST}{n}") for n in range(200)]
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("x")
    refs = [{"type": "image_group", "images": images}]
    builder.assistant(MARK, metadata={"content_references": refs})
    # Act
    _run(tmp_path, builder, online=True, fetch=fetch)
    # Assert: it stopped after the first group of six. The limit leaves room for a second
    # one.
    assert len(calls) <= 12


def test_a_picture_the_exporter_put_after_the_words(tmp_path: Path) -> None:
    """A picture that the extension can't place goes to the end of the reply.

    It is the right one only if there is just one place that it can be from.
    """
    # Arrange: a single place, and a saved reply with an addition at its start and a source
    # behind its first paragraph.
    one = f'{TERRIERS}\n\n<AsyncImage query="A"/>\n\n{MASTIFFS}'
    saved = (
        f"> [!info]- Web search\n> - dogs\n\n{TERRIERS} ([a.example](https://a.example/x))\n\n"
        f"{MASTIFFS}\n\n{_image(1)}"
    )
    # Act and Assert: the picture goes back to its place.
    assert _shown(tmp_path / "one", _dogs(one), saved) == {"A": "1"}
    # Arrange: with a second message in the reply, it may be the other one's.
    two = _dogs(
        f'{TERRIERS}\n\n<AsyncImage query="A"/>\n\nMore.',
        f'{MASTIFFS}\n\n<AsyncImage query="B"/>\n\nEnd.',
    )
    saved = f"{TERRIERS}\n\nMore.\n\n{MASTIFFS} End.\n\n{_image(1)}"
    # Act and Assert: neither of them gets it.
    assert _shown(tmp_path / "two", two, saved) == {}


def test_the_same_ending_does_not_make_it_the_same_reply(tmp_path: Path) -> None:
    """The whole reply has to be the same, and not only the words around the picture.

    Once, 40 letters before and after it were compared. A reply about huskies and one about
    malamutes, which ended with the same sentence, showed the same dog.
    """
    # Arrange: a last sentence that is long enough to look like proof.
    ending = "Here is a photograph showing how the animal looks in its normal environment."
    ours = f'Malamutes pull heavy loads.\n\n{ending}\n\n<AsyncImage query="malamute"/>'
    saved = f"Huskies run long distances.\n\n{ending}\n\n{_image(1)}"
    # Act and Assert: the first sentence differs, so there is no picture.
    assert _shown(tmp_path, _dogs(ours), saved) == {}


def test_replies_that_differ_only_in_a_link_are_not_the_same(tmp_path: Path) -> None:
    """The name of a link is a word of the reply, and can be the only difference.

    Names of links were left out of the comparison, as the extension adds links of its own.
    Two shops were then the same.
    """
    # Arrange: the same long text about two shops.
    words = "They sell good food for dogs of every size, and they deliver it the same week."
    ours = (
        f'Buy it at <Link url="https://b.example" title="Bowl and Bone"/>. {words}\n\n'
        '<AsyncImage query="shop"/>'
    )
    # Act and Assert: with another shop, there is no picture.
    saved = f"Buy it at [Paw Pantry](https://p.example). {words}\n\n{_image(1)}"
    assert _shown(tmp_path / "other", _dogs(ours), saved) == {}
    # Act and Assert: with the same shop there is one, so the link itself is no obstacle.
    saved = saved.replace("Paw Pantry", "Bowl and Bone")
    assert _shown(tmp_path / "same", _dogs(ours), saved) == {"shop": "1"}


def test_a_picture_in_the_code_of_a_saved_chat_is_not_one(tmp_path: Path) -> None:
    """A link to a picture in a code example shows how it is written, and is no picture."""
    # Arrange: the same example in both versions, and a place whose picture wasn't saved.
    code = f"```\n{_image(1)}\n```"
    ours = f'{TERRIERS}\n\n<AsyncImage query="A"/>\n\n{code}\n\n{MASTIFFS}'
    # Act and Assert: the picture in the example isn't taken for the missing one.
    assert _shown(tmp_path, _dogs(ours), f"{TERRIERS}\n\n{code}\n\n{MASTIFFS}") == {}


# ------------------------------------------------------------------------ options


def _command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *options: str) -> list[str]:
    """Run the command on a chat with two web pictures.

    The user's own settings are not read, or the result would depend on the computer.

    Args:
        tmp_path: The folder of the test, with its own configuration file if there is one.
        monkeypatch: Puts the stand-ins for the server and the settings in place.
        *options: What is added to the command line.

    Returns:
        The addresses it asked for.
    """
    asked: list[str] = []

    def fetch(address: str) -> bytes:
        """Note the address, and answer with a picture.

        Args:
            address: What is asked for.

        Returns:
            The same picture each time.
        """
        asked.append(address)
        return PNG

    monkeypatch.setattr(cli, "WebPictures", functools.partial(WebPictures, fetch=fetch))
    monkeypatch.setattr(cli, "config_path", lambda: tmp_path / "config.toml")
    monkeypatch.setattr("convoviz.config.config_path", lambda: tmp_path / "config.toml")
    export = write_export(tmp_path / "e.zip", [_older().build()])
    args = [str(export), "-o", str(tmp_path / "out"), "--no-insights", *options]
    assert cli.app(args, result_action="return_value") == 0
    return asked


def test_nothing_is_downloaded_without_the_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The promise not to go online has to hold for the command that the user types.

    ``WebPictures`` is tested by itself above. If the command gave it the wrong value, those
    tests would not notice.
    """
    # Act and Assert: without the option, no address is asked for.
    assert _command(tmp_path, monkeypatch) == []
    # Act and Assert: with it, both are. Otherwise a command that never downloads would
    # pass, too.
    assert sorted(_command(tmp_path, monkeypatch, "--web-pictures")) == sorted(BOTH)


def test_the_options_can_be_set_in_the_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What is set in the file is the default, and the command line has the last word."""
    # Arrange: both settings, with a "~" for the user's folder, which Python doesn't replace
    # by itself.
    path = tmp_path / "config.toml"
    path.write_text("web_pictures = true\nsaved_chats = '~/chats'", encoding="utf-8")
    # Act
    config = load_config(path)
    # Assert: both are there, and the path is a real one.
    assert config.web_pictures
    assert config.saved_chats == Path("~/chats").expanduser()
    # Arrange: only the setting for downloads is left, since the other folder doesn't exist.
    path.write_text("web_pictures = true", encoding="utf-8")
    # Act and Assert: "no" on the command line wins over "yes" in the file.
    assert _command(tmp_path, monkeypatch, "--no-web-pictures") == []
    # Act and Assert: without a word on the command line, the file counts.
    assert len(_command(tmp_path, monkeypatch)) == 2


# Arrange: a word in quotes that Python would take for "yes", a number for a folder, and a
# folder name of only a space.
@pytest.mark.parametrize("line", ["web_pictures = 'yes'", "saved_chats = 1", "saved_chats = ' '"])
def test_wrong_settings_are_refused(tmp_path: Path, line: str) -> None:
    """A setting that makes no sense must not be guessed at, above all not one about privacy."""
    # Arrange: a file with one wrong line.
    path = tmp_path / "config.toml"
    path.write_text(line, encoding="utf-8")
    # Act and Assert: it is refused, and the message names the setting, so that the user
    # finds it.
    with pytest.raises(ConfigError, match=line.split(" ", maxsplit=1)[0]):
        load_config(path)


def test_a_missing_folder_of_saved_chats_stops_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A typing mistake in the folder must be seen before the run and not after it.

    Otherwise the user gets an archive without the pictures, and no hint why.
    """
    # Arrange: a folder that doesn't exist.
    export = write_export(tmp_path / "e.zip", [_older().build()])
    args = [str(export), "-o", str(tmp_path / "out"), "--saved-chats", str(tmp_path / "none")]
    # Act and Assert: the command says that it failed.
    assert cli.app(args, result_action="return_value") != 0
    # Assert: the message says what is wrong, and nothing was written.
    assert "There is no folder" in "".join(capsys.readouterr())
    assert not (tmp_path / "out").exists()


def _in_a_table(tmp_path: Path, saved: str) -> list[str]:
    """Put a group of pictures into a cell of a table, with a cell after it.

    Args:
        tmp_path: The folder of the test.
        saved: The reply in the saved chat, which decides whether the pictures are found.

    Returns:
        The lines of the table in the note, up to the first empty line.
    """
    markup = (
        "<table><table-row><table-cell>Dogs</table-cell><table-cell>Weight</table-cell>"
        '</table-row><table-row><table-cell>Terrier <AsyncImageGroup query={["a | b"]}/>'
        f"</table-cell><table-cell>9 kg</table-cell></table-row></table>\n\n{TERRIERS}"
    )
    chats = _chat_with(tmp_path / "chats", saved)
    out, _ = _run(tmp_path, _dogs(markup), saved_chats=chats)
    (note,) = (out / "conversations").rglob("*.md")
    lines = note.read_text(encoding="utf-8").split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("|"))
    return lines[start : lines.index("", start)]


def test_pictures_in_a_table_stay_in_their_cell(tmp_path: Path) -> None:
    """A table has one line for each row, and the pictures are more than one.

    Written below each other, they ended the table. The weight after them became loose text.
    """
    # Arrange: two pictures for the one place in the cell.
    words = f"Dogs Weight Terrier {_image(1)} {_image(2)} 9 kg {TERRIERS}"
    # Act
    lines = _in_a_table(tmp_path, words)
    # Assert: still four lines, with both pictures in the one cell and the weight in the
    # next. The "|" of their name has a backslash, or it would end the cell.
    assert len(lines) == 4
    assert re.fullmatch(
        r"\| Terrier<br>!\[a \\\| b\]\(\S+\)<br>!\[a \\\| b\]\(\S+\) \| 9 kg \|", lines[3]
    )


def test_pictures_in_a_table_that_were_not_found_are_named_there(tmp_path: Path) -> None:
    """The words that stand for a missing picture must fit into the cell as well."""
    # Arrange and Act: a saved chat with other words, so nothing is found.
    lines = _in_a_table(tmp_path, "Another chat.")
    # Assert: the row is whole, and says in its cell that pictures were there. The "|" of
    # their name doesn't end it.
    assert len(lines) == 4
    assert "were here" in lines[3]
    assert lines[3].endswith("| 9 kg |")


def test_links_and_pictures_in_a_table_stay_on_its_line(tmp_path: Path) -> None:
    """In older replies, a picture has a link below it, and one that is missing is a list.

    Both are more than one line, and both have to fit into the cell.
    """
    # Arrange: a cell with two pictures. One is downloaded and the other is gone, so that
    # both forms are in the cell at once.
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("show me")
    images = [
        _picture("Red | dark", "https://a.example/red", f"{HOST}red"),
        _picture("Blue", "https://b.example/blue", f"{HOST}blue"),
    ]
    cells = f"<table-cell>{MARK}</table-cell><table-cell>9 kg</table-cell>"
    ref = {"type": "image_group", "images": images}
    builder.assistant(
        f"<table><table-row>{cells}</table-row></table>", metadata={"content_references": [ref]}
    )
    # Act
    fetch = _answers({f"{HOST}red": PNG, f"{HOST}blue": _gone(f"{HOST}blue")})
    text, _, _ = _write(tmp_path, builder, online=True, fetch=fetch)
    # Assert: one line with everything, and every "|" in a title has a backslash.
    (line,) = [line for line in text.split("\n") if "9 kg" in line]
    assert re.fullmatch(
        r"\| !\[Red \\\| dark\]\([^ ]+\)<br>\*\[Red \\\| dark\]\(\S+\)\*<br>"
        r"- \[Blue\]\(\S+\) \| 9 kg \|",
        line,
    )


def test_pictures_in_a_list_stay_in_its_item(tmp_path: Path) -> None:
    """In a list, a picture that isn't indented ends the item, and with it the list."""
    # Arrange: an item with two pictures and another item after it.
    builder = _dogs(
        f'<list><list-item>{TERRIERS}\n\n<AsyncImageGroup query={{["terrier"]}}/></list-item>'
        f"<list-item>{MASTIFFS}</list-item></list>"
    )
    saved = _chat_with(tmp_path / "chats", f"{TERRIERS} {_image(1)} {_image(2)} {MASTIFFS}")
    # Act
    out, _ = _run(tmp_path, builder, saved_chats=saved)
    # Assert: both are indented as far as the words of the item.
    (note,) = (out / "conversations").rglob("*.md")
    lines = note.read_text(encoding="utf-8").split("\n")
    assert len([line for line in lines if line.startswith("  ![terrier](")]) == 2


# Arrange: a list, a quote, and a list in a quote. The lines below need spaces, the ">"
# again, or both.
@pytest.mark.parametrize(
    ("before", "below"), [("- Dogs: ", "  "), ("> Dogs: ", "> "), ("> 1. Dogs: ", ">    ")]
)
def test_pictures_after_words_stay_in_their_list_or_quote(
    tmp_path: Path, before: str, below: str
) -> None:
    """After words in a list or quote, the next picture's line has to be marked like the first.

    Only the first one stood behind the words, and all the others fell out.
    """
    # Arrange and Act: words before the pictures, on the same line.
    lines = _group_in(tmp_path, before, "")
    # Assert: the first is behind the words, and the second below it in the same container.
    # A second list mark would have made a new item.
    assert lines[0].startswith(f"{before}![terrier](")
    assert lines[1].startswith(f"{below}![terrier](")


def test_pictures_in_a_plain_table_stay_on_its_line(tmp_path: Path) -> None:
    """A table can be written in plain Markdown, too, without ChatGPT's own tags.

    The pictures are then found in ordinary text, where only the "|" shows that this is a
    cell.
    """
    # Arrange and Act: a group in the first cell, with another cell after it.
    (line,) = _group_in(tmp_path, "| Dog | Weight |\n|---|---|\n| ", " | 9 kg |")
    # Assert: one line with both pictures and the weight.
    assert re.fullmatch(r"\| !\[terrier\]\(\S+\)<br>!\[terrier\]\(\S+\) \| 9 kg \|", line)


# Arrange: the last row of the table, and its first line, which is followed by the dashes
# that make it a table.
@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("Dog | Weight\n---|---\nHusky | 20 kg\nTerrier ", " | 9 kg"),
        ("Terrier ", " | 9 kg\n---|---\nHusky | 20 kg"),
    ],
    ids=["row", "head"],
)
def test_pictures_in_a_table_without_outer_lines_stay_on_its_line(
    tmp_path: Path, before: str, after: str
) -> None:
    """Markdown also accepts tables without a "|" at the start and the end of a line.

    Such a line looks like any sentence with a "|" in it. Only the lines around it tell.
    """
    # Arrange and Act: a group within such a line.
    (line,) = _group_in(tmp_path, before, after)
    # Assert: the line is the same as before, with both pictures in it and a break between
    # them.
    words = before.rpartition("\n")[2] + "@" + after.partition("\n")[0]
    picture = r"!\[terrier\]\(\S+\)"
    assert re.fullmatch(re.escape(words).replace("@", f"{picture}<br>{picture}"), line)


def test_words_with_a_line_between_them_are_no_table(tmp_path: Path) -> None:
    """This is the other side of the test above: a "|" alone doesn't make a table."""
    # Arrange: a table that has ended before the pictures: by an empty line, by a heading,
    # and by the pictures themselves, which are on a line of their own.
    table = "Dog | Weight\n---|---\nHusky | 20 kg"
    for number, between in enumerate(["\n\nThis | that: ", "\n### Dogs: ", "\n"]):
        # Act and Assert: the two pictures are on two lines, so they weren't taken for a
        # cell.
        assert len(_group_in(tmp_path / str(number), f"{table}{between}", "")) == 2


def test_a_picture_right_below_a_table_is_not_a_row_of_it(tmp_path: Path) -> None:
    """Markdown takes a line right below a table for another row of it.

    The picture would then be in the first cell of a new row.
    """
    # Arrange: no empty line between the table and the picture, as ChatGPT writes it.
    builder = _dogs('| a | b |\n|---|---|\n| 1 | 2 |\n<AsyncImage query="A"/>\n\nBye.')
    # Act
    text, _, _ = _write(tmp_path, builder)
    # Assert: there is an empty line on both sides now.
    assert "| 1 | 2 |\n\n*(A picture from the web was here: A.)*\n\nBye." in text


# Prompts that once counted as the same. They differ in signs, a word in angle brackets, an
# emoji, a list at the end, or the case.
PROMPTS = [
    ("dogs C++", "dogs C#"),
    ("dogs <husky>", "dogs <malamute>"),
    ("dogs \N{DOG FACE}", "dogs \N{WOLF FACE}"),
    ("dogs", "dogs\n\n**Breeds:**\n- Malamute"),
    ("dogs", "Dogs"),
]


@pytest.mark.parametrize(("ours", "saved"), PROMPTS)
def test_a_reply_to_another_prompt_is_another_reply(tmp_path: Path, ours: str, saved: str) -> None:
    """The same words can be the reply to two prompts, with other pictures.

    Such prompts once counted as the same, because only their letters were compared, and one
    could contain the other.
    """
    # Arrange: a reply that fits in both cases, so that only the prompt can make the
    # difference.
    reply = f'{TERRIERS}\n\n<AsyncImage query="A"/>'
    text = f"{TERRIERS}\n\n{_image(1)}"
    # Act and Assert: with the same prompt there is a picture, so the signs in it are no
    # obstacle. With the other one there is none.
    for name, prompt, there in (("same", ours, {"A": "1"}), ("other", saved, {})):
        builder = ConversationBuilder(conversation_id=CHAT)
        builder.user(ours)
        builder.assistant(reply)
        chats = _chat_with(tmp_path / name / "chats", text, prompt)
        out, _ = _run(tmp_path / name, builder, saved_chats=chats)
        assert {p.name[0]: p.read_bytes()[-1:].decode() for p in _saved(out)} == there


# Arrange: the ways in which the extension writes a file: as a link, as a link for Obsidian,
# as one it couldn't get, by its name alone, and with a number that it had to add.
@pytest.mark.parametrize(
    "item",
    [
        "[a \\[b\\].pdf](files/a%20%5Bb%5D.pdf) (text only)",
        "![[files/a.png]]",
        "⚠️ a.pdf — could not download: 404",
        "a.pdf",
        "a.pdf (text only)",
        "[a (2).pdf](files/a%20%282%29.pdf)",
    ],
)
def test_the_files_of_a_prompt_are_not_part_of_it(tmp_path: Path, item: str) -> None:
    """The extension lists the files of a prompt below it, and the export has them elsewhere.

    Prompts with a file would otherwise never be the same.
    """
    # Arrange: the export has one file for the prompt, and the saved chat has the list.
    builder = ConversationBuilder(conversation_id=CHAT)
    file = A_PDF | {"name": "a [b].pdf"} if "b" in item else A_PDF
    builder.user("dogs", metadata={"attachments": [file]})
    builder.assistant(f'{TERRIERS}\n\n<AsyncImage query="A"/>')
    prompt = f"dogs\n\n**Files:**\n- {item}"
    chats = _chat_with(tmp_path / "chats", f"{TERRIERS}\n\n{_image(1)}", prompt)
    # Act
    out, _ = _run(tmp_path, builder, saved_chats=chats)
    # Assert: the picture was found, so the list was not taken for words of the prompt.
    assert len(_saved(out)) == 1


def test_a_list_at_the_end_of_a_reply_is_part_of_it(tmp_path: Path) -> None:
    """A list at the end of a reply can be the extension's or the reply's own.

    Only the first may be missing in the export.
    """
    # Arrange: a reply without any list.
    reply = f'{TERRIERS}\n\n<AsyncImage query="A"/>'
    builder = _dogs(reply)
    image = f"{TERRIERS}\n\n{_image(1)}"
    files = f"{image}\n\n**Files:**\n- [a.pdf](files/a.pdf)\n- ⚠️ b.pdf — could not download: 404"
    # Act and Assert: with a list of files, it is the same reply.
    assert _shown(tmp_path / "files", builder, files) == {"A": "1"}
    # Act and Assert: a list of breeds is what the reply says, so it is another one.
    assert _shown(tmp_path / "words", builder, f"{image}\n\n**Breeds:**\n- Malamute") == {}


# Arrange: lists that look like the extension's, with something after them, so that they are
# none in the end. And openings of links that never close.
@pytest.mark.parametrize(
    "text",
    [
        "**Options:**\n" + "- Name - what it is\n" * 20_000 + "\nBye.",
        "**Options:**\n" + "- [a](files/b) - c\n" * 20_000 + "\nBye.",
        "](" * 50_000,
        "![a](" * 50_000,
    ],
    ids=["list", "files", "links", "pictures"],
)
def test_a_long_saved_reply_is_read_quickly(text: str) -> None:
    """A saved chat must not be able to hold up the run.

    A line such as "- Name - what it is" could once be read in two ways. With 30 of them in
    a list, convoviz was still busy after 15 seconds, and each further one doubled the time.
    """
    # Act: the two functions that read a saved text.
    start = time.perf_counter()
    pictures_module._saved_parts(text)
    pictures_module._saved_prompt(text)
    # Assert: a time that a slow computer keeps too.
    assert time.perf_counter() - start < 10


def _group_in(tmp_path: Path, before: str, after: str) -> list[str]:
    """Put two pictures between two texts, and see how the note shows them.

    Args:
        tmp_path: The folder of the test.
        before: What is right before them in the reply.
        after: What is right after them.

    Returns:
        The lines of the note that have a picture in them. How many there are tells whether
        the pictures are on one line or below each other.
    """
    builder = _dogs(
        f'{TERRIERS}\n\n{before}<AsyncImageGroup query={{["terrier"]}}/>{after}\n\n{MASTIFFS}'
    )
    text = f"{TERRIERS}\n\n{before}{_image(1)} {_image(2)}{after}\n\n{MASTIFFS}"
    out, _ = _run(tmp_path, builder, saved_chats=_chat_with(tmp_path / "chats", text))
    (note,) = (out / "conversations").rglob("*.md")
    return [line for line in note.read_text(encoding="utf-8").split("\n") if "![" in line]


# Arrange: the saved prompt with other spaces or signs, with a list of files that fits or
# doesn't, with more or fewer words, and empty. The prompt in the export always has one
# file, "a.pdf".
@pytest.mark.parametrize(
    ("ours", "saved", "is_same"),
    [
        ("dogs", "dogs", True),
        ("dogs", "dogs  \n", True),
        ("dogs", "Dogs!", False),
        ("dogs", "dogs\n\n**Files:**\n- [a.pdf](files/a.pdf)", True),
        ("dogs", "dogs\n\n**Files:**\n- a.pdf\n- b.pdf", False),
        ("dogs", "dogs\n\n**Files:**\n- [b.pdf](files/b.pdf)", False),
        ("dogs", "dogs\n\n**Files:**\n- ![[files/b.png]]", False),
        ("dogs", "dogs\n\n**Files:**\n- ⚠️ b.pdf — could not download: 404", False),
        ("dogs", "dogs\n\n**Files:**\n- [a.pdf](files/a.pdf)\n- [b.pdf](files/b.pdf)", False),
        ("dogs, a husky", "dogs", False),
        ("dogs", "dogs, a husky", False),
        ("dogs", "", False),
    ],
)
def test_a_picture_needs_the_same_prompt(
    tmp_path: Path, ours: str, saved: str, *, is_same: bool
) -> None:
    """A picture is used only if the prompt before the reply is the same as well.

    What may be missing is narrow: spaces, and a list of the files that really came with the
    prompt. A list with any other file can be one that the user typed.
    """
    # Arrange: a reply that fits, and the prompt of the case in place of "dogs".
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user(ours, metadata={"attachments": [A_PDF]})
    builder.assistant(f'{TERRIERS}\n\n<AsyncImage query="A"/>')
    chats = _chat_with(tmp_path / "chats", f"{TERRIERS}\n\n{_image(1)}")
    text = (chats / "Chat.md").read_text(encoding="utf-8").replace("\ndogs\n", f"\n{saved}\n")
    (chats / "Chat.md").write_text(text, encoding="utf-8")
    # Act
    out, _ = _run(tmp_path, builder, saved_chats=chats)
    # Assert: there is a picture exactly if it is the same prompt.
    assert bool(_saved(out)) == is_same


def test_a_link_that_is_part_of_the_reply_must_be_the_same(tmp_path: Path) -> None:
    """A link that is a word of a sentence isn't one that the extension added.

    Links to sources, which it adds, are in round brackets. This one isn't, so it must be in
    both versions.
    """
    # Arrange: the saved reply has a link named "Malamute".
    reply = f'{TERRIERS} See [{{}}](https://a.example).\n\n<AsyncImage query="A"/>'
    saved = f"{TERRIERS} See [Malamute](https://a.example).\n\n{_image(1)}"
    # Act and Assert: the same link in the export is no obstacle.
    assert _shown(tmp_path / "one", _dogs(reply.format("Malamute")), saved) == {"A": "1"}
    # Act and Assert: with another name, or without a link, it is another reply.
    assert _shown(tmp_path / "two", _dogs(reply.format("Husky")), saved) == {}
    without = f'{TERRIERS} See.\n\n<AsyncImage query="A"/>'
    assert _shown(tmp_path / "three", _dogs(without), saved) == {}


def test_a_place_that_can_be_read_in_two_ways_gets_no_picture(tmp_path: Path) -> None:
    """Two ways to compare the versions can put the picture at different places.

    Then the first one that is found must not decide.
    """
    # Arrange: the saved picture is between two equal words, and each of them can be the
    # reply's own or a link that the extension added.
    builder = _dogs(f'{TERRIERS}\n\nWoof.\n\n<AsyncImage query="A"/>\n\nWoof.')
    # Act and Assert: without the links there is only one way, and the picture is found.
    link = "([Woof](https://a.example))"
    clear = f"{TERRIERS}\n\nWoof.\n\n{_image(1)}\n\nWoof."
    assert _shown(tmp_path / "clear", builder, clear) == {"A": "1"}
    # Act and Assert: with them there are two, and it stays missing.
    doubt = f"{TERRIERS}\n\n{link}\n\n{_image(1)}\n\n{link}\n\nWoof."
    assert _shown(tmp_path / "doubt", builder, doubt) == {}


def test_a_title_that_changes_only_in_case_keeps_the_only_copy(tmp_path: Path) -> None:
    """A title that changes from "Lake" to "lake" once deleted the only copy.

    On Windows, the new name leads to the old file. The old name was taken for a leftover
    with an identical copy, and that copy was the file itself.
    """

    def lake(title: str) -> ConversationBuilder:
        """Make a chat with one picture, whose address stays the same whatever its title is.

        Args:
            title: Its title.

        Returns:
            The chat.
        """
        builder = ConversationBuilder(conversation_id=CHAT)
        builder.user("show me")
        images = [_picture(title, "https://a.example/lake", f"{HOST}lake")]
        ref = {"type": "image_group", "images": images}
        builder.assistant(MARK, metadata={"content_references": [ref]})
        return builder

    # Arrange: the picture is saved under its first title.
    _write(tmp_path, lake("Lake"), online=True, fetch=_answers({f"{HOST}lake": PNG}))
    # Act: several runs with the new title, as the damage could also come one run later.
    for _ in range(3):
        text, saved, _ = _write(tmp_path, lake("lake"), fetch=_never)
        # Assert: one file, and the link in the note leads to the picture.
        assert len(saved) == 1
        (link,) = re.findall(r"!\[lake\]\((web-pictures/[^)]*)\)", text)
        (note,) = (tmp_path / "out" / "conversations").rglob("*.md")
        assert (note.parent / unquote(link)).read_bytes() == PNG
        # Assert: the link has the file's exact name. Windows would open it in any case, but
        # Linux wouldn't.
        names = [path.name for path in (note.parent / "web-pictures").iterdir()]
        assert names == [unquote(link).split("/")[1]]


def test_a_folder_of_pictures_is_listed_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All notes of a year share one folder of pictures.

    Every note once opened all of them. The number grows with the square of the archive, to
    40,200 for 200 chats with one picture each.
    """
    # Arrange: eight chats with one picture each.
    builders = []
    for number in range(8):
        builder = ConversationBuilder(conversation_id=f"0000000{number}{CHAT[8:]}")
        builder.user("show me")
        images = [_picture("Red", "https://a.example/red", f"{HOST}red")]
        ref = {"type": "image_group", "images": images}
        builder.assistant(MARK, metadata={"content_references": [ref]})
        builders.append(builder.build())
    source = ExportSource.open(write_export(tmp_path / "e.zip", builders), tmp_path)
    export = load_export([source], Diagnostics())

    def write(**options: Any) -> None:
        """Write all eight chats, as one run.

        Args:
            **options: What the user chose for web pictures, and what stands in for the
                server.
        """
        pictures = WebPictures(Diagnostics(), **options)
        options_ = RenderOptions(timezone=UTC)
        Writer(tmp_path / "out", options_, Diagnostics(), pictures=pictures).write(export)

    # Arrange: the pictures are saved, and from here on it is noted which files are opened.
    write(online=True, fetch=_answers({f"{HOST}red": PNG}))
    opened: list[Path] = []
    kind = pictures_module._kind
    monkeypatch.setattr(pictures_module, "_kind", lambda path: opened.append(path) or kind(path))
    # Act: a second run, which finds everything in the folder.
    write(fetch=_never)
    # Assert: a few looks for each picture. All of them for each note would be at least 64.
    assert len(_saved(tmp_path / "out")) == 8
    assert len(opened) <= 3 * 8


def test_a_large_saved_picture_is_never_whole_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A picture on the disk can be of any size, unlike one that is downloaded.

    Reading a very large one as a whole could use up the memory.
    """
    # Arrange: a picture in a saved chat, and a stand-in for ``read_bytes``, which reads a
    # whole file at once, that refuses pictures.
    builder = _dogs(f'{TERRIERS}\n\n<AsyncImage query="A"/>')
    chats = _chat_with(tmp_path / "chats", f"{TERRIERS}\n\n{_image(1)}")
    read_bytes = Path.read_bytes

    def read(path: Path) -> bytes:
        """Read a file, unless it is a picture.

        Args:
            path: The file.

        Returns:
            Its content.
        """
        assert path.suffix != ".jpg"
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    # Act: copy it, find it again where it is, and move it with the note. Each of these
    # compares or copies the file in its own way.
    for layout in ("year", "year", "month"):
        out, _ = _run(tmp_path, builder, saved_chats=chats, layout=layout)
    monkeypatch.undo()
    # Assert: it is one file, and whole.
    assert [p.read_bytes() for p in _saved(out)] == [JPG + b"1"]


# Arrange: the file came with another prompt, or the prompt with the list is in the export
# as well.
@pytest.mark.parametrize("typed", [False, True])
def test_a_list_that_the_user_typed_is_part_of_the_prompt(tmp_path: Path, *, typed: bool) -> None:
    """A list with the name of a file can be a list that the user typed.

    Its entry looks like the extension's list of files, so a prompt with it once was the
    same as the prompt without it.
    """
    # Arrange: the saved prompt has a list that the prompt in the export lacks, although its
    # file is somewhere in the chat.
    listed = "dogs\n\n**Options:**\n- a.pdf"
    file = {"attachments": [A_PDF]}
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("dogs", metadata=file if typed else {})
    builder.assistant(f'{TERRIERS}\n\n<AsyncImage query="A"/>')
    builder.user(listed if typed else "Read this.", metadata=file)
    builder.assistant("Done.")
    chats = _chat_with(tmp_path / "chats", f"{TERRIERS}\n\n{_image(1)}", listed)
    # Act
    out, _ = _run(tmp_path, builder, saved_chats=chats)
    # Assert: there is no picture.
    assert _saved(out) == []


def test_a_picture_stays_on_its_side_of_words_that_one_version_may_lack(tmp_path: Path) -> None:
    """Words that may be missing still have an order.

    The place of a picture was once counted only in the letters that both versions must
    have. A picture before a caption and one after it had the same place, so the wrong one
    was used.
    """
    # Arrange: a drawing whose caption may be missing in the saved chat.
    drawing = '<svg viewBox="0 0 9 9"><g/></svg>\n<caption>A husky in the snow</caption>'
    builder = _dogs(f'{TERRIERS}\n\n<AsyncImage query="A"/>\n\n{drawing}\n\n{MASTIFFS}')
    caption = "A husky in the snow"
    # Act and Assert: on the same side of the caption, it is the same picture.
    same = f"{TERRIERS}\n\n{_image(1)}\n\n{caption}\n\n{MASTIFFS}"
    assert _shown(tmp_path / "same", builder, same) == {"A": "1"}
    # Act and Assert: on the other side, it must be another one.
    other_side = f"{TERRIERS}\n\n{caption}\n\n{_image(1)}\n\n{MASTIFFS}"
    assert _shown(tmp_path / "other", builder, other_side) == {}
    # Act and Assert: without the caption, no side can be wrong, so that is no reason to
    # refuse it.
    without = f"{TERRIERS}\n\n{_image(1)}\n\n{MASTIFFS}"
    assert _shown(tmp_path / "without", builder, without) == {"A": "1"}


# Arrange: lines that are far enough in to be in the item above them, also after an empty
# line, below an inner list, and below a second line of words. Then lines that are not: with
# too few spaces, after a paragraph that ended the list, and with no list at all.
@pytest.mark.parametrize(
    ("before", "is_inside"),
    [
        ("- Dogs\n  ", True),
        ("- Dogs\n\n  ", True),
        ("- Pets\n  - Dogs\n  ", True),
        ("1. Dogs\n   and more\n   ", True),
        ("1. Dogs\n ", False),
        ("- Dogs\n\nOther words\n  ", False),
        ("Dogs\n  ", False),
    ],
)
def test_pictures_below_the_words_of_an_item_stay_in_it(
    tmp_path: Path, before: str, *, is_inside: bool
) -> None:
    """Pictures on a line of their own can still be part of an item.

    Whether they are depends on their indentation and on the item above them. They were once
    put outside, which ended the list before its last item.
    """
    # Arrange and Act: the pictures below the item, and another item after them.
    lines = _group_in(tmp_path, before, "\n- Cats")
    # Assert: both have the spaces that keep them in the item, or none if they are in none.
    indent = before.rpartition("\n")[2] if is_inside else ""
    assert [line.partition("!")[0] for line in lines] == [indent, indent]
