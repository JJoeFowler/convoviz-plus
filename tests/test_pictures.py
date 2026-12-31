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

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 20
JPG = b"\xff\xd8\xff" + b"\0" * 20
CHAT = "1a2b3c4d-0000-4000-8000-000000000001"
HOST = "https://images.openai.com/"
MARK = "\ue200image_group\ue202{}\ue201"
PAGES = "- [Red](<https://a.example/red>)\n- [Blue $5](<https://b.example/blue>)"


def _picture(title: str, page: str, content: str, small: str | None = None) -> dict[str, Any]:
    result = {"url": page, "title": title, "content_url": content, "thumbnail_url": small}
    return {"image_result": result}


def _older(**position: Any) -> ConversationBuilder:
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


NEWER = """<box><title>Dogs</title>
A first dog, small and very lively, with a coat that needs a lot of brushing.
<AsyncImage ref="turn1image0"/>
<AsyncImage query="a | big dog"/></box>"""


def _newer() -> ConversationBuilder:
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("dogs")
    builder.assistant(NEWER)
    return builder


def _saved_chat(folder: Path, pictures: str) -> Path:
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
    raise AssertionError(address)


def _answers(answers: dict[str, bytes | Exception]) -> Callable[[str], bytes]:
    def fetch(address: str) -> bytes:
        answer = answers[address]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return fetch


def _gone(address: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(address, 404, "gone", HTTPMessage(), None)


def test_nothing_is_downloaded_unless_asked(tmp_path: Path) -> None:
    text, saved, diagnostics = _write(tmp_path, _older(), fetch=_never)
    assert PAGES.replace("$", "\\$") in text
    assert not saved
    assert not diagnostics.counters["missing_web_pictures"]


def test_older_pictures_are_downloaded_beside_the_note(tmp_path: Path) -> None:
    fetch = _answers({f"{HOST}red": PNG, f"{HOST}blue": JPG})
    text, saved, _ = _write(tmp_path, _older(), online=True, fetch=fetch)
    assert [name.split(" (")[0] for name in saved] == ["Blue $5", "Red"]
    assert [name[-4:] for name in saved] == [".jpg", ".png"]
    assert "![Red](web-pictures/Red%20%281a2b3c4d-" in text
    assert "*[Red](<https://a.example/red>)*" in text
    assert (
        text.index("Before.") < text.index("![Red]") < text.index("![Blue") < text.index("After.")
    )


def test_a_list_that_says_where_it_belongs_is_put_there(tmp_path: Path) -> None:
    plain = _write(tmp_path / "a", _older())[0]
    assert _write(tmp_path / "b", _older(matched_text=MARK))[0] == plain


def test_picture_lists_without_a_place_are_taken_in_order() -> None:
    def ref(name: str) -> dict[str, Any]:
        return {"type": "image_v2", "images": [{"title": name, "url": f"https://{name}.example"}]}

    short = "\ue200i\ue202turn0image0\ue201"
    meta = {"content_references": [ref("one"), ref("two")]}
    both = render_text(f"{short}First.\n\n{MARK}\n\nSecond.", meta, Diagnostics())
    assert both.text.strip() == (
        "- [one](<https://one.example>)\n\nFirst.\n\n- [two](<https://two.example>)\n\nSecond."
    )
    # With one marker for two lists, nothing says which list it means.
    assert render_text(f"{short}First.", meta, Diagnostics()).text.strip() == "First."


def test_a_picture_stays_when_its_address_stops_working(tmp_path: Path) -> None:
    fetch = _answers({f"{HOST}red": PNG, f"{HOST}blue": JPG})
    first = _write(tmp_path, _older(), online=True, fetch=fetch)
    assert _write(tmp_path, _older(), online=True, fetch=_never)[:2] == first[:2]
    assert _write(tmp_path, _older(), fetch=_never)[:2] == first[:2]


@pytest.mark.parametrize("bad", [_gone("x"), b"<html>no</html>", b"<svg></svg>", b""])
def test_a_picture_that_cannot_be_had_stays_a_link(tmp_path: Path, bad: bytes | Exception) -> None:
    fetch = _answers({f"{HOST}red": PNG, f"{HOST}blue": bad})
    text, saved, diagnostics = _write(tmp_path, _older(), online=True, fetch=fetch)
    assert len(saved) == 1
    assert "\n- [Blue \\$5](<https://b.example/blue>)\n" in text
    assert diagnostics.counters["missing_web_pictures"] == 1
    assert not diagnostics.errors


def test_it_stops_trying_without_a_connection(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetch(address: str) -> bytes:
        calls.append(address)
        raise OSError("no network")

    diagnostics = Diagnostics()
    pictures = WebPictures(diagnostics, online=True, fetch=fetch)
    source = ExportSource.open(write_export(tmp_path / "e.zip", [_older().build()]), tmp_path)
    (conversation,) = load_export([source], Diagnostics()).conversations
    for _ in range(10):
        assert list(pictures.files(conversation, [tmp_path])) == []
    assert len(calls) == 6
    assert len(diagnostics.warnings) == 1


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
    assert not is_picture_address(address)
    with pytest.raises(OSError, match="picture host"):
        download(address)
    request = urllib.request.Request(f"{HOST}a")  # noqa: S310 - never opened
    answer = io.BytesIO()
    assert _SameHost().redirect_request(request, answer, 302, "", HTTPMessage(), address) is None


def test_newer_pictures_come_from_a_saved_chat(tmp_path: Path) -> None:
    links = "![One \\[1\\]](files/web-image-01.jpg)\n\n![Two](files/web-image-02.png)"
    chats = _saved_chat(tmp_path / "chats", links)
    text, saved, diagnostics = _write(tmp_path, _newer(), saved_chats=chats, fetch=_never)
    assert [name.split(" (")[0] for name in saved] == ["Picture", "a big dog"]
    assert text.index("![Picture](web-pictures/") < text.index("![a \\| big dog](web-pictures/")
    assert "was here" not in text
    assert diagnostics.counters["web_pictures"] == 2


@pytest.mark.parametrize(
    "links",
    [
        "",
        "![One](files/web-image-01.jpg)",
        "![One](files/web-image-01.jpg)\n\n![Two](files/../../web-image-02.png)",
    ],
)
def test_a_saved_chat_that_does_not_match_is_not_used(tmp_path: Path, links: str) -> None:
    chats = _saved_chat(tmp_path / "chats", links)
    text, saved, _ = _write(tmp_path, _newer(), saved_chats=chats)
    assert not saved
    assert "*(A picture from the web was here.)*" in text
    assert "*(A picture from the web was here: a \\| big dog.)*" in text


# ------------------------------------------------------------ keeping what is saved

BOTH: dict[str, bytes | Exception] = {f"{HOST}red": PNG, f"{HOST}blue": JPG}


def _run(tmp_path: Path, builder: ConversationBuilder, **options: Any) -> tuple[Path, Diagnostics]:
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
    return sorted(out.rglob("web-pictures/*"))


def test_pictures_follow_a_note_to_another_folder(tmp_path: Path) -> None:
    out, _ = _run(tmp_path, _older(), online=True, fetch=_answers(BOTH))
    red = next(p for p in _saved(out) if p.name.startswith("Red"))
    edited = PNG + b"edited by the user"
    red.write_bytes(edited)
    _run(tmp_path, _older(), fetch=_never)
    _run(tmp_path, _older(), layout="month", fetch=_never)
    (note,) = (out / "conversations").rglob("*.md")
    beside = {p.name: p.read_bytes() for p in (note.parent / "web-pictures").iterdir()}
    assert sorted(beside.values()) == sorted([edited, JPG])
    assert red.read_bytes() == edited  # what the user changed is never removed
    assert "![Red](web-pictures/" in note.read_text(encoding="utf-8")

    (out / "mine").mkdir()
    note = note.rename(out / "mine" / note.name)
    _run(tmp_path, _older(), layout="month", fetch=_never)
    assert len(list((out / "mine" / "web-pictures").iterdir())) == 2


@pytest.mark.parametrize("problem", [IncompleteRead(b""), InvalidURL("x"), TimeoutError()])
def test_a_failed_download_does_not_stop_the_run(tmp_path: Path, problem: Exception) -> None:
    fetch = _answers({f"{HOST}red": problem, f"{HOST}blue": JPG})
    out, _ = _run(tmp_path, _older(), online=True, fetch=fetch)
    assert len(_saved(out)) == 1
    assert (out / "index.md").exists()


def test_a_picture_that_cannot_be_written_does_not_cost_the_note(tmp_path: Path) -> None:
    out, _ = _run(tmp_path, _older())
    (note,) = (out / "conversations").rglob("*.md")
    (note.parent / "web-pictures").write_text("a file of the user", encoding="utf-8")
    _, diagnostics = _run(tmp_path, _older(), online=True, fetch=_answers(BOTH))
    assert "- [Red](<https://a.example/red>)" in note.read_text(encoding="utf-8")
    assert len(diagnostics.warnings) == 2
    assert not diagnostics.errors


def test_a_list_inside_a_longer_one_is_not_confused_with_it(tmp_path: Path) -> None:
    red = _picture("Red", "https://a.example/red", f"{HOST}red")
    blue = _picture("Blue", "https://b.example/blue", f"{HOST}blue")
    refs = [{"type": "image_group", "images": images} for images in ([red], [red, blue], [red])]
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("x")
    text = f"One.\n\n{MARK}\n\nTwo.\n\n{MARK}\n\nThree.\n\n{MARK}\n\nFour."
    builder.assistant(text, metadata={"content_references": refs})
    out, _ = _run(tmp_path, builder, online=True, fetch=_answers(BOTH))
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
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("show me")
    images = [_picture(title, "https://a.example/red", f"{HOST}red")]
    refs = [{"type": "image_group", "images": images}] if picture else []
    builder.assistant(f"Before.\n\n{MARK}\n\nAfter.", metadata={"content_references": refs})
    return builder


def test_a_picture_that_the_export_no_longer_has_is_kept(tmp_path: Path) -> None:
    out, _ = _run(tmp_path, _one("Red"), online=True, fetch=_answers(BOTH))
    (red,) = _saved(out)
    _run(tmp_path, _one("Red", picture=False), fetch=_never)
    assert red.read_bytes() == PNG

    # When a later export has it again, it is there.
    _run(tmp_path, _one("Red"), fetch=_never)
    (note,) = (out / "conversations").rglob("*.md")
    assert "![Red](web-pictures/" in note.read_text(encoding="utf-8")


def test_a_picture_with_a_new_title_is_not_lost(tmp_path: Path) -> None:
    out, _ = _run(tmp_path, _one("Red"), online=True, fetch=_answers(BOTH))
    _run(tmp_path, _one("Crimson"), fetch=_never)
    (picture,) = _saved(out)
    assert picture.name.startswith("Crimson (")
    assert picture.read_bytes() == PNG
    (note,) = (out / "conversations").rglob("*.md")
    assert "![Crimson](web-pictures/Crimson" in note.read_text(encoding="utf-8")


def test_a_damaged_file_does_not_hide_a_good_copy(tmp_path: Path) -> None:
    out, _ = _run(tmp_path, _one("Red"), online=True, fetch=_answers(BOTH))
    (good,) = _saved(out)
    damaged = out / "conversations" / "2026" / "01" / "web-pictures" / good.name
    damaged.parent.mkdir(parents=True)
    damaged.write_bytes(b"damaged")
    _run(tmp_path, _one("Red"), layout="month", fetch=_never)
    assert damaged.read_bytes() == b"damaged"
    assert PNG in [path.read_bytes() for path in _saved(out)]
    (note,) = (out / "conversations").rglob("*.md")
    (name,) = re.findall(r"!\[Red\]\(([^)]*)\)", note.read_text(encoding="utf-8"))
    assert (note.parent / unquote(name)).read_bytes() == PNG


def test_an_edited_note_keeps_its_pictures(tmp_path: Path) -> None:
    out, _ = _run(tmp_path, _one("Red"), online=True, fetch=_answers(BOTH))
    (note,) = (out / "conversations").rglob("*.md")
    note.write_text(note.read_text(encoding="utf-8") + "mine\n", encoding="utf-8")
    pictures = _saved(out)
    _run(tmp_path, _one("Red"), layout="month", fetch=_never)
    assert note.exists()
    assert _saved(out) == pictures


# ------------------------------------------------------------ where a picture goes


def test_a_list_like_the_pictures_in_code_is_left_alone(tmp_path: Path) -> None:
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
    text = _write(tmp_path, builder, online=True, fetch=_answers(BOTH))[0]
    assert code in text
    assert text.index(code) < text.index("The picture:") < text.index("![Red](web-pictures/")


def test_lists_that_look_the_same_keep_their_own_pictures(tmp_path: Path) -> None:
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
    out, _ = _run(tmp_path, builder, online=True, fetch=fetch)
    (note,) = (out / "conversations").rglob("*.md")
    shown = re.findall(r"!\[Lake\]\(([^)]*)\)", note.read_text(encoding="utf-8"))
    assert [(note.parent / unquote(name)).read_bytes()[-1:] for name in shown] == [b"1", b"2"]


# ------------------------------------------------------------ how a picture comes in


def _received_from(parts: Iterable[bytes], seconds: float) -> bytes:
    """What is read of an answer that comes in as ``parts``, in at most ``seconds``."""
    here, there = socket.socketpair()

    def send() -> None:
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


_HEAD = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"


def test_a_whole_picture_is_received() -> None:
    assert _received_from([_HEAD % 6, b"abc", b"def"], 10) == b"abcdef"
    assert _received_from([b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n", b"abc"], 10) == b"abc"


def test_a_picture_that_comes_in_too_slowly_is_given_up() -> None:
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        _received_from(itertools.chain([_HEAD % 100_000], itertools.repeat(b"x", 2_000)), 0.2)
    assert time.monotonic() - start < 10


def test_half_a_picture_is_refused() -> None:
    with pytest.raises(OSError, match="cut off"):
        _received_from([_HEAD % 6, b"abc"], 10)


def test_pictures_are_not_all_in_memory_at_once(tmp_path: Path) -> None:
    images = [_picture(f"P{n}", f"https://a.example/{n}", f"{HOST}{n}") for n in range(30)]
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("x")
    refs = [{"type": "image_group", "images": images}]
    builder.assistant(MARK, metadata={"content_references": refs})
    ahead: list[int] = []
    fetched = itertools.count(1)

    def fetch(_: str) -> bytes:
        ahead.append(next(fetched) - len(_saved(tmp_path / "out")))
        return PNG

    out, _ = _run(tmp_path, builder, online=True, fetch=fetch)
    assert len(_saved(out)) == 30
    assert max(ahead) <= 7


# ------------------------------------------------------------ which picture is which

TERRIERS = "The first paragraph is about small terriers and it is long enough."
MASTIFFS = "The second paragraph is about large mastiffs and it is long enough."


def _dogs(*replies: str, branches: bool = False) -> ConversationBuilder:
    builder = ConversationBuilder(conversation_id=CHAT)
    prompt = builder.user("dogs")
    for reply in replies:
        builder.assistant(reply, **({"parent": prompt} if branches else {}))
    return builder


def _chat_with(folder: Path, reply: str) -> Path:
    (folder / "files").mkdir(parents=True)
    for number in range(1, 5):
        (folder / "files" / f"web-image-0{number}.jpg").write_bytes(JPG + str(number).encode())
    (folder / "Chat.md").write_text(
        f"---\nconversation_id: {CHAT}\n---\n\n## User · 2026-12-15 12:24\n\ndogs\n\n"
        f"## ChatGPT · 2026-12-15 12:24\n\n{reply}\n",
        encoding="utf-8",
    )
    return folder


def _shown(tmp_path: Path, builder: ConversationBuilder, saved: str) -> dict[str, str]:
    """The number of the picture shown under each name."""
    out, _ = _run(tmp_path, builder, saved_chats=_chat_with(tmp_path / "chats", saved))
    return {p.name.split(" (")[0]: p.read_bytes()[-1:].decode() for p in _saved(out)}


def _image(number: int) -> str:
    return f"![x](files/web-image-0{number}.jpg)"


def test_two_messages_of_one_reply_with_a_picture_missing(tmp_path: Path) -> None:
    builder = _dogs(
        f'{TERRIERS}\n\n<AsyncImage query="terrier"/>',
        f'{MASTIFFS}\n\n<AsyncImage query="mastiff"/>',
    )
    saved = f"{TERRIERS}\n\n{MASTIFFS}\n\n{_image(1)}"
    assert _shown(tmp_path, builder, saved) == {"mastiff": "1"}


def test_a_group_takes_all_the_pictures_where_it_was(tmp_path: Path) -> None:
    builder = _dogs(
        f'{TERRIERS}\n\n<AsyncImageGroup query={{["terrier"]}}/>\n\n{MASTIFFS}\n\n'
        '<AsyncImage query="mastiff"/>'
    )
    saved = f"{TERRIERS}\n\n{_image(1)}\n{_image(2)}\n\n{MASTIFFS}"
    out, _ = _run(tmp_path, builder, saved_chats=_chat_with(tmp_path / "chats", saved))
    assert [p.read_bytes()[-1:] for p in _saved(out)] in ([b"1", b"2"], [b"2", b"1"])
    (note,) = (out / "conversations").rglob("*.md")
    text = note.read_text(encoding="utf-8")
    assert text.index("small terriers") < text.index("![terrier]") < text.index("large mastiffs")
    assert text.count("![terrier]") == 2
    assert "*(A picture from the web was here: mastiff.)*" in text


def test_a_regenerated_reply_gets_no_picture_of_the_other(tmp_path: Path) -> None:
    builder = _dogs(
        f'{TERRIERS}\n\nIt barks.\n\n<AsyncImage query="A"/>',
        f'{TERRIERS}\n\nIt sleeps.\n\n<AsyncImage query="B"/>',
        branches=True,
    )
    assert _shown(tmp_path, builder, f"{TERRIERS}\n\nIt sleeps.\n\n{_image(1)}") == {"B": "1"}


def test_the_same_words_twice_leave_a_doubt(tmp_path: Path) -> None:
    reply = f'{TERRIERS}\n\n<AsyncImage query="A"/>'
    builder = _dogs(reply, reply.replace('"A"', '"B"'), branches=True)
    assert _shown(tmp_path, builder, f"{TERRIERS}\n\n{_image(1)}") == {}


def test_long_descriptions_and_drawings_do_not_get_in_the_way(tmp_path: Path) -> None:
    builder = _dogs(
        f'{TERRIERS}\n\n<AsyncImage query="a small brown terrier that runs outside all day"/>\n'
        '<AsyncImage query="a large grey mastiff that sleeps inside all day"/>'
    )
    saved = f"![Diagram 1](files/diagram-01.png)\n\n{TERRIERS}\n\n{_image(1)}\n\n{_image(2)}"
    shown = _shown(tmp_path, builder, saved)
    assert {name.split()[1]: number for name, number in shown.items()} == {
        "small": "1",
        "large": "2",
    }


def test_a_note_of_convoviz_is_not_a_saved_chat(tmp_path: Path) -> None:
    builder = _dogs(f'{TERRIERS}\n\n<AsyncImage query="A"/>')
    _chat_with(tmp_path / "chats", f"{TERRIERS}\n\n{_image(1)}")
    os.utime(tmp_path / "chats" / "Chat.md", (1, 1))
    _run(tmp_path, builder)
    out, _ = _run(tmp_path, builder, saved_chats=tmp_path)
    assert len(_saved(out)) == 1


def test_a_chat_with_many_pictures_stops_early_without_a_connection(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetch(address: str) -> bytes:
        calls.append(address)
        raise OSError("no network")

    images = [_picture(f"P{n}", f"https://a.example/{n}", f"{HOST}{n}") for n in range(200)]
    builder = ConversationBuilder(conversation_id=CHAT)
    builder.user("x")
    refs = [{"type": "image_group", "images": images}]
    builder.assistant(MARK, metadata={"content_references": refs})
    _run(tmp_path, builder, online=True, fetch=fetch)
    assert len(calls) <= 12


def test_a_picture_the_exporter_put_after_the_words(tmp_path: Path) -> None:
    one = f'{TERRIERS}\n\n<AsyncImage query="A"/>\n\n{MASTIFFS}'
    saved = (
        f"> [!info]- Web search\n> - dogs\n\n{TERRIERS} [a.example](https://a.example/x)\n\n"
        f"{MASTIFFS}\n\n{_image(1)}"
    )
    assert _shown(tmp_path / "one", _dogs(one), saved) == {"A": "1"}
    # With a second message in the reply, it may be the other one's.
    two = _dogs(
        f'{TERRIERS}\n\n<AsyncImage query="A"/>\n\nMore.',
        f'{MASTIFFS}\n\n<AsyncImage query="B"/>\n\nEnd.',
    )
    saved = f"{TERRIERS}\n\nMore.\n\n{MASTIFFS} End.\n\n{_image(1)}"
    assert _shown(tmp_path / "two", two, saved) == {}


def test_the_same_ending_does_not_make_it_the_same_reply(tmp_path: Path) -> None:
    ending = "Here is a photograph showing how the animal looks in its normal environment."
    ours = f'Malamutes pull heavy loads.\n\n{ending}\n\n<AsyncImage query="malamute"/>'
    saved = f"Huskies run long distances.\n\n{ending}\n\n{_image(1)}"
    assert _shown(tmp_path, _dogs(ours), saved) == {}


def test_replies_that_differ_only_in_a_link_are_not_the_same(tmp_path: Path) -> None:
    words = "They sell good food for dogs of every size, and they deliver it the same week."
    ours = (
        f'Buy it at <Link url="https://b.example" title="Bowl and Bone"/>. {words}\n\n'
        '<AsyncImage query="shop"/>'
    )
    saved = f"Buy it at [Paw Pantry](https://p.example). {words}\n\n{_image(1)}"
    assert _shown(tmp_path / "other", _dogs(ours), saved) == {}
    saved = saved.replace("Paw Pantry", "Bowl and Bone")
    assert _shown(tmp_path / "same", _dogs(ours), saved) == {"shop": "1"}


def test_a_picture_in_the_code_of_a_saved_chat_is_not_one(tmp_path: Path) -> None:
    code = f"```\n{_image(1)}\n```"
    ours = f'{TERRIERS}\n\n<AsyncImage query="A"/>\n\n{code}\n\n{MASTIFFS}'
    assert _shown(tmp_path, _dogs(ours), f"{TERRIERS}\n\n{code}\n\n{MASTIFFS}") == {}


# ------------------------------------------------------------------------ options


def _command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *options: str) -> list[str]:
    """Run convoviz on a chat with two web pictures; returns the addresses it asked for."""
    asked: list[str] = []

    def fetch(address: str) -> bytes:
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
    assert _command(tmp_path, monkeypatch) == []
    assert sorted(_command(tmp_path, monkeypatch, "--web-pictures")) == sorted(BOTH)


def test_the_options_can_be_set_in_the_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.toml"
    path.write_text("web_pictures = true\nsaved_chats = '~/chats'", encoding="utf-8")
    config = load_config(path)
    assert config.web_pictures
    assert config.saved_chats == Path("~/chats").expanduser()
    path.write_text("web_pictures = true", encoding="utf-8")
    assert _command(tmp_path, monkeypatch, "--no-web-pictures") == []
    assert len(_command(tmp_path, monkeypatch)) == 2


@pytest.mark.parametrize("line", ["web_pictures = 'yes'", "saved_chats = 1", "saved_chats = ' '"])
def test_wrong_settings_are_refused(tmp_path: Path, line: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(line, encoding="utf-8")
    with pytest.raises(ConfigError, match=line.split(" ", maxsplit=1)[0]):
        load_config(path)


def test_a_missing_folder_of_saved_chats_stops_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    export = write_export(tmp_path / "e.zip", [_older().build()])
    args = [str(export), "-o", str(tmp_path / "out"), "--saved-chats", str(tmp_path / "none")]
    assert cli.app(args, result_action="return_value") != 0
    assert "There is no folder" in "".join(capsys.readouterr())
    assert not (tmp_path / "out").exists()
