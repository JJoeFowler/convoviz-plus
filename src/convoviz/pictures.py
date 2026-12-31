"""Pictures from the web that ChatGPT showed, which an export only points to.

A ChatGPT export has no such picture in it. Older replies have the address of OpenAI's
copy, which can be downloaded for as long as OpenAI keeps it. Newer replies have only the
words that were searched for: those pictures can be taken from the chat as the browser
extension AI Chat Exporter saved it.

Nothing is downloaded unless the user asks for it, and then only from OpenAI's picture
host. The sites the pictures come from are never contacted.
"""

from __future__ import annotations

import hashlib
import itertools
import os
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import IO, TYPE_CHECKING
from urllib.parse import urlsplit

from convoviz.assets import sniff_extension
from convoviz.fsnames import safe_stem
from convoviz.model import DrawingBlock, TextBlock, strip_citations
from convoviz.tree import all_messages

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from http.client import HTTPMessage

    from convoviz.diagnostics import Diagnostics
    from convoviz.model import Conversation, Message, WebPicture

PICTURES_DIR = "web-pictures"
PICTURE_HOST = "images.openai.com"
_EXTENSIONS = frozenset({".png", ".jpg", ".gif", ".webp", ".avif"})
_MAX_BYTES = 20 * 1024 * 1024
_TIMEOUT_SECONDS = 20
_DOWNLOADS_AT_ONCE = 6
# After this many failures in a row without any answer, the computer is likely offline.
_MAX_FAILURES = 6


def is_picture_address(address: str) -> bool:
    """Whether ``address`` is on OpenAI's picture host, over HTTPS and without a login."""
    try:
        parts = urlsplit(address)
        port = parts.port
    except ValueError:
        return False
    host_only = parts.username is None and parts.password is None and port in (None, 443)
    return parts.scheme == "https" and parts.hostname == PICTURE_HOST and host_only


class _SameHost(urllib.request.HTTPRedirectHandler):
    """Refuses to follow a redirect to any other host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        """The request to go on with, or None to stop with an ``HTTPError``."""
        if not is_picture_address(newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(address: str) -> bytes:
    """The picture at ``address``. Raises ``OSError`` if it can't be had."""
    if not is_picture_address(address):
        raise OSError("not on OpenAI's picture host")
    request = urllib.request.Request(address, headers={"User-Agent": "convoviz"})  # noqa: S310 - checked above
    opener = urllib.request.build_opener(_SameHost)
    with opener.open(request, timeout=_TIMEOUT_SECONDS) as response:
        data = response.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise OSError("the picture is too large")
    return data


class WebPictures:
    """Finds the web pictures of conversations: saved before, by the extension, or online."""

    def __init__(
        self,
        diagnostics: Diagnostics,
        *,
        online: bool = False,
        saved_chats: Path | None = None,
        fetch: Callable[[str], bytes] = download,
    ) -> None:
        self.diagnostics = diagnostics
        self.online = online
        self.saved = SavedChats(saved_chats) if saved_chats else None
        self.fetch = fetch
        self._failures = 0
        self._gave_up = False

    @property
    def wanted(self) -> bool:
        """Whether the user asked for web pictures."""
        return self.online or self.saved is not None

    def files(
        self, conversation: Conversation, folders: list[Path]
    ) -> dict[str, list[tuple[str, bytes]]]:
        """The pictures that can be had, by ``WebPicture.key``: path from the note, and data.

        One that is already beside a note in ``folders`` is used as it is, also when
        nothing was asked for in this run, so that a picture stays after its address
        stops working.
        """
        pictures = {p.key: p for m in all_messages(conversation) for p in _pictures(m)}
        if not pictures:
            return {}
        saved = _already_there(folders)
        found: dict[str, list[bytes]] = {}
        for key, picture in pictures.items():
            files = (saved.get(_name(conversation, picture, n)) for n in itertools.count())
            if data := [_read(p) for p in itertools.takewhile(bool, files) if p]:
                found[key] = [d for d in data if d]
        if self.saved is not None:
            for key, data in self.saved.pictures(conversation).items():
                found.setdefault(key, data)
        if self.online:
            found |= self._downloaded([p for k, p in pictures.items() if k not in found])
        result: dict[str, list[tuple[str, bytes]]] = {}
        for key, data in found.items():
            named = [
                (f"{PICTURES_DIR}/{_name(conversation, pictures[key], n)}{extension}", item)
                for n, item in enumerate(data)
                if (extension := sniff_extension(item[:16])) in _EXTENSIONS
            ]
            if named:
                result[key] = named
        if self.wanted:
            self.diagnostics.count("web_pictures", sum(map(len, result.values())))
            self.diagnostics.count("missing_web_pictures", len(pictures) - len(result))
        return result

    def _downloaded(self, pictures: list[WebPicture]) -> dict[str, list[bytes]]:
        waiting = [(p.key, p.address) for p in pictures if p.address]
        found: dict[str, list[bytes]] = {}
        with ThreadPoolExecutor(_DOWNLOADS_AT_ONCE) as pool:
            while waiting and self._failures < _MAX_FAILURES:
                now, waiting = waiting[:_DOWNLOADS_AT_ONCE], waiting[_DOWNLOADS_AT_ONCE:]
                results = pool.map(self._try, [address for _, address in now])
                for (key, _), (data, answered) in zip(now, results, strict=True):
                    if data is not None:
                        found[key] = [data]
                    self._failures = 0 if answered else self._failures + 1
        if self._failures >= _MAX_FAILURES and not self._gave_up:
            self._gave_up = True
            self.diagnostics.warn(
                f"could not reach {PICTURE_HOST}, so the remaining web pictures were left "
                "out; run convoviz again to fetch them"
            )
        return found

    def _try(self, address: str) -> tuple[bytes | None, bool]:
        """The picture, and whether the host answered at all."""
        try:
            return self.fetch(address), True
        except urllib.error.HTTPError as exc:
            exc.close()
            return None, True
        except (OSError, ValueError, HTTPException):
            return None, False


def _pictures(message: Message) -> list[WebPicture]:
    return [
        picture
        for block in message.blocks
        if isinstance(block, TextBlock)
        for group in block.pictures
        for picture in group.pictures
    ]


def _name(conversation: Conversation, picture: WebPicture, number: int = 0) -> str:
    """A file name without its extension, the same on every run."""
    stem = safe_stem(picture.title, fallback="Picture", max_bytes=80)
    key = f"{picture.key}#{number}" if number else picture.key
    digest = hashlib.sha256(key.encode("utf-8", "replace")).hexdigest()[:8]
    return f"{stem} ({conversation.id.replace('-', '')[:8]}-{digest})"


def _already_there(folders: list[Path]) -> dict[str, Path]:
    """The picture files beside the notes in ``folders``; an earlier folder wins."""
    found: dict[str, Path] = {}
    for folder in folders:
        try:
            files = [p for p in (folder / PICTURES_DIR).iterdir() if p.suffix in _EXTENSIONS]
        except OSError:
            continue
        for path in files:
            found.setdefault(path.stem, path)
    return found


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


# ------------------------------------------------------- chats saved by the extension

_CHAT_ID_RE = re.compile(r'^conversation_id:\s*"?([\w-]+)"?\s*$', re.MULTILINE)
_TURN_RE = re.compile(r"^## .+ · \d{4}-\d\d-\d\d \d\d:\d\d\s*$", re.MULTILINE)
_IMAGE_RE = re.compile(r"!\[(?:\\.|[^\]\\\n])*\]\(([^)\n]*)\)")
_SAVED_PICTURE_RE = re.compile(r"files/web-image-\d{1,6}\.[a-z]{3,4}")
_LINK_TARGET_RE = re.compile(r"\]\([^)\n]*\)")
# The exporter adds a quote for each web search, and links to the sources.
_QUOTE_OR_LINK_RE = re.compile(r"^>[^\n]*|\[(?:\\.|[^\[\]\\\n])*\]\([^)\n]*\)", re.MULTILINE)
_TAG_RE = re.compile(r"<[^<>]*>")
_NOT_A_WORD_RE = re.compile(r"[\W_]+")
# Letters compared before and after a picture, and how many must be there in all.
_COMPARED = 40
_ENOUGH = 30


@dataclass(slots=True)
class _Place[T]:
    """Pictures with no words between them, and the letters around them."""

    before: str
    pictures: list[T]
    after: str = ""
    source: str = ""  # all the text before it


class SavedChats:
    """Chats that AI Chat Exporter saved: a folder each, with a note and ``files/``."""

    def __init__(self, folder: Path) -> None:
        self._notes: dict[str, Path] = {}
        newest: dict[str, float] = {}
        for path in _markdown_files(folder):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                changed = path.stat().st_mtime
            except OSError:
                continue
            # A note that convoviz wrote has the same property, but not these pictures.
            if not text.startswith("---") or "](files/web-image-" not in text:
                continue
            match = _CHAT_ID_RE.search(text[:4096])
            if match and changed > newest.get(match[1], float("-inf")):
                self._notes[match[1]], newest[match[1]] = path, changed

    def pictures(self, conversation: Conversation) -> dict[str, list[bytes]]:
        """The conversation's pictures without a page, by ``WebPicture.key``.

        A picture is taken only if the words around it are the same in both, are found
        once, and leave no doubt which picture is which. Otherwise it stays missing.
        """
        note = self._notes.get(conversation.id)
        if note is None:
            return {}
        try:
            text = note.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return {}
        turns = [_saved_places(turn) for turn in _TURN_RE.split(text)]
        saved = [place for turn in turns for place in turn]
        matches: dict[int, list[_Place[WebPicture]]] = {}
        for message in all_messages(conversation):
            places = _places(message)
            for place in places:
                same = [i for i, other in enumerate(saved) if _same_place(place, other)]
                if not same and len(places) == 1:
                    same = _put_at_the_end(message, turns)
                if len(same) == 1:
                    matches.setdefault(same[0], []).append(place)
        found: dict[str, list[bytes]] = {}
        for index, places in matches.items():
            files = [_read(note.parent / file) for file in saved[index].pictures]
            data = [item for item in files if item]
            if len(places) != 1 or len(data) != len(files):
                continue
            wanted = places[0].pictures
            if len(wanted) == 1 and wanted[0].several:
                found[wanted[0].key] = data
            elif len(wanted) == len(data) and not any(p.several for p in wanted):
                found |= {p.key: [item] for p, item in zip(wanted, data, strict=True)}
        return found


def _markdown_files(folder: Path) -> Iterator[Path]:
    for parent, folders, names in os.walk(folder):
        folders[:] = sorted(f for f in folders if f != "files" and not f.startswith("."))
        yield from (Path(parent, name) for name in sorted(names) if name.endswith(".md"))


def _words(text: str) -> str:
    """The letters and digits of ``text``, without addresses and tags."""
    text = _TAG_RE.sub(" ", _LINK_TARGET_RE.sub("]", text))
    return _NOT_A_WORD_RE.sub("", text).casefold()


def _own_words(text: str) -> str:
    return _words(_QUOTE_OR_LINK_RE.sub(" ", text))


def _placed[T](parts: list[tuple[str, T | None]]) -> list[_Place[T]]:
    """The places of the pictures in ``parts``, each a text and the picture after it."""
    places: list[_Place[T]] = []
    before = source = ""
    for text, picture in parts:
        source += text
        words = _words(text)
        if words and places:
            places[-1].after = (places[-1].after + words)[:_COMPARED]
        before += words
        if picture is None:
            continue
        if places and not places[-1].after:
            places[-1].pictures.append(picture)
        else:
            places.append(_Place(before[-_COMPARED:], [picture], source=source))
    return places


def _saved_places(turn: str) -> list[_Place[str]]:
    parts: list[tuple[str, str | None]] = []
    position = 0
    for match in _IMAGE_RE.finditer(turn):
        file = match[1] if _SAVED_PICTURE_RE.fullmatch(match[1]) else None
        parts.append((turn[position : match.start()], file))
        position = match.end()
    return _placed([*parts, (turn[position:], None)])


def _places(message: Message) -> list[_Place[WebPicture]]:
    parts: list[tuple[str, WebPicture | None]] = []
    for block in message.blocks:
        if isinstance(block, DrawingBlock):
            parts.append((block.caption, None))
        if not isinstance(block, TextBlock):
            continue
        position = 0
        for group in block.pictures:
            start = block.text.find(group.text, position)
            if start < 0 or group.pictures[0].link:
                continue
            parts.append((strip_citations(block.text[position:start]), group.pictures[0]))
            position = start + len(group.text)
        parts.append((strip_citations(block.text[position:]), None))
    return _placed(parts)


def _same_place(ours: _Place[WebPicture], saved: _Place[str]) -> bool:
    """Whether the words around both are the same, as far as both have any."""
    before = min(len(ours.before), len(saved.before))
    after = min(len(ours.after), len(saved.after))
    return (
        before + after >= _ENOUGH
        and ours.before[len(ours.before) - before :] == saved.before[len(saved.before) - before :]
        and ours.after[:after] == saved.after[:after]
    )


def _put_at_the_end(message: Message, turns: list[list[_Place[str]]]) -> list[int]:
    """Where a message's only picture is, if the exporter put it after the words.

    It does so with a picture it can't place. Only a turn with that picture alone counts,
    and only if its words are those of the message from the first to the last.
    """
    words = _own_words(
        "\n".join(
            strip_citations(_without_pictures(block))
            if isinstance(block, TextBlock)
            else block.caption
            for block in message.blocks
            if isinstance(block, (DrawingBlock, TextBlock))
        )
    )
    found: list[int] = []
    index = 0
    for turn in turns:
        if (
            len(turn) == 1
            and not turn[0].after
            and len(words) >= _ENOUGH
            and _own_words(turn[0].source) == words
        ):
            found.append(index)
        index += len(turn)
    return found


def _without_pictures(block: TextBlock) -> str:
    text = block.text
    for group in block.pictures:
        text = text.replace(group.text, "", 1)
    return text
