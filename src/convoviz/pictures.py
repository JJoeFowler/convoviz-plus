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
import html
import itertools
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path
from typing import IO, TYPE_CHECKING
from urllib.parse import urlsplit

from convoviz.assets import sniff_extension
from convoviz.fsnames import safe_stem
from convoviz.markdown import split_fenced
from convoviz.model import (
    AttachmentBlock,
    DocumentBlock,
    DrawingBlock,
    FileTextBlock,
    ReasoningBlock,
    TextBlock,
    WebPicture,
    strip_citations,
)
from convoviz.tree import all_messages

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from http.client import HTTPMessage, HTTPResponse
    from pathlib import PurePath

    from convoviz.diagnostics import Diagnostics
    from convoviz.model import Conversation, Message, Node

PICTURES_DIR = "web-pictures"
PICTURE_HOST = "images.openai.com"
_EXTENSIONS = frozenset({".png", ".jpg", ".gif", ".webp", ".avif"})
_MAX_BYTES = 20 * 1024 * 1024
_TIMEOUT_SECONDS = 20  # without any answer
# For one picture, however steadily it comes in; the last wait may end after it.
_DEADLINE_SECONDS = 60
_CHUNK_BYTES = 64 * 1024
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
    deadline = time.monotonic() + _DEADLINE_SECONDS
    with opener.open(request, timeout=_TIMEOUT_SECONDS) as response:
        return _received(response, deadline)


def _received(response: HTTPResponse, deadline: float) -> bytes:
    """The whole answer, if it is short enough and there by ``deadline``."""
    expected = response.length  # now, as only some versions of Python count it down
    data = bytearray()
    # ``read1`` returns what has come in so far; ``read`` would wait for all of it.
    while chunk := response.read1(_CHUNK_BYTES):
        data += chunk
        if len(data) > _MAX_BYTES:
            raise OSError("the picture is too large")
        if time.monotonic() > deadline:
            raise TimeoutError("the picture takes too long")
    if expected is not None and len(data) < expected:
        raise OSError("the picture was cut off")
    return bytes(data)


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
        self._folders: dict[Path, dict[str, list[Path]]] = {}

    @property
    def wanted(self) -> bool:
        """Whether the user asked for web pictures."""
        return self.online or self.saved is not None

    def files(
        self, conversation: Conversation, folders: list[Path]
    ) -> Iterator[tuple[str, str, bytes | Path]]:
        """The pictures that can be had: ``WebPicture.key``, path from the note, and data.

        One that is already beside a note in ``folders`` is used as it is, also when
        nothing was asked for in this run, so that a picture stays after its address
        stops working. A picture that is a file already comes as its path, and no more than
        a few others are in memory at once, so save each before asking for the next.
        """
        pictures = {p.key: p for m in all_messages(conversation) for p in _pictures(m)}
        if not pictures:
            return
        found: dict[str, list[Path]] = {}
        for key in pictures:
            files = (
                self._already_there(folders, _identity(conversation, key, n))
                for n in itertools.count()
            )
            if there := [path for path in itertools.takewhile(bool, files) if path]:
                found[key] = there
        if self.saved is not None:
            for key, there in self.saved.pictures(conversation).items():
                found.setdefault(key, there)
        shown: Counter[str] = Counter()
        for key, there in found.items():
            for n, path in enumerate(there):
                shown[key] += 1
                yield key, _path(conversation, pictures[key], n, _kind(path)), path
        if self.online:
            for key, data in self._downloaded([p for k, p in pictures.items() if k not in found]):
                if (extension := sniff_extension(data[:16])) in _EXTENSIONS:
                    shown[key] += 1
                    yield key, _path(conversation, pictures[key], 0, extension), data
        if self.wanted:
            self.diagnostics.count("web_pictures", shown.total())
            self.diagnostics.count("missing_web_pictures", len(pictures) - len(shown))

    def _already_there(self, folders: list[Path], identity: str) -> Path | None:
        """The file of a picture beside the notes in ``folders``, or None.

        An earlier folder wins, but not with a file that can't be read or isn't a picture.
        Many notes share a folder, so each is listed only once: what a run adds to it is for
        a note that is done.
        """
        for folder in folders:
            if folder not in self._folders:
                self._folders[folder] = _by_identity(folder / PICTURES_DIR)
            for path in self._folders[folder].get(identity, ()):
                if _kind(path):
                    return path
        return None

    def _downloaded(self, pictures: list[WebPicture]) -> Iterator[tuple[str, bytes]]:
        waiting = [(p.key, p.address) for p in pictures if p.address]
        with ThreadPoolExecutor(_DOWNLOADS_AT_ONCE) as pool:
            while waiting and self._failures < _MAX_FAILURES:
                now, waiting = waiting[:_DOWNLOADS_AT_ONCE], waiting[_DOWNLOADS_AT_ONCE:]
                results = pool.map(self._try, [address for _, address in now])
                for (key, _), (data, answered) in zip(now, results, strict=True):
                    self._failures = 0 if answered else self._failures + 1
                    if data is not None:
                        yield key, data
        if self._failures >= _MAX_FAILURES and not self._gave_up:
            self._gave_up = True
            self.diagnostics.warn(
                f"could not reach {PICTURE_HOST}, so the remaining web pictures were left "
                "out; run convoviz again to fetch them"
            )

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
        if isinstance(block, (ReasoningBlock, TextBlock))
        for group in block.pictures
        for picture in group.pictures
    ]


# The part of a picture's file name that says which picture it is, whatever its title.
_IDENTITY_RE = re.compile(r"\(([^()]*-[0-9a-f]{8})\)(?: \(\d+\))?$")


def _identity(conversation: Conversation, key: str, number: int = 0) -> str:
    if number:
        key = f"{key}#{number}"
    digest = hashlib.sha256(key.encode("utf-8", "replace")).hexdigest()[:8]
    return f"{conversation.id.replace('-', '')[:8]}-{digest}"


def picture_identity(path: PurePath) -> str | None:
    """Which picture a file in a ``web-pictures`` folder is; None if its name doesn't say."""
    match = _IDENTITY_RE.search(path.stem)
    return match[1] if match else None


def _path(conversation: Conversation, picture: WebPicture, number: int, extension: str) -> str:
    """Where a picture goes, from the note: the same on every run for the same title."""
    stem = safe_stem(picture.title, fallback="Picture", max_bytes=80)
    name = f"{stem} ({_identity(conversation, picture.key, number)}){extension}"
    return f"{PICTURES_DIR}/{name}"


def _by_identity(folder: Path) -> dict[str, list[Path]]:
    """The files in a ``web-pictures`` folder, by the picture that their names say they are."""
    found: dict[str, list[Path]] = {}
    try:
        files = sorted(folder.iterdir())
    except OSError:
        return found
    for path in files:
        if identity := picture_identity(path):
            found.setdefault(identity, []).append(path)
    return found


def _kind(path: Path) -> str:
    """The extension that the file's content asks for, or nothing if it is no picture."""
    try:
        with path.open("rb") as file:
            extension = sniff_extension(file.read(16))
    except OSError:
        return ""
    return extension if extension in _EXTENSIONS else ""


# ------------------------------------------------------- chats saved by the extension

_CHAT_ID_RE = re.compile(r'^conversation_id:\s*"?([\w-]+)"?\s*$', re.MULTILINE)
_TURN_RE = re.compile(r"^## .+ · \d{4}-\d\d-\d\d \d\d:\d\d\s*$", re.MULTILINE)
_IMAGE_RE = re.compile(r"!\[(?:\\.|[^\]\\\n]){0,2000}\]\(([^)\n]{0,2000})\)")
_SAVED_PICTURE_RE = re.compile(r"files/web-image-\d{1,6}\.[a-z]{3,4}")
_LINK_TARGET_RE = re.compile(r"\]\([^)\n]{0,2000}\)")  # longer than any address
_TAG_RE = re.compile(r"<[^<>]*>")
_NOT_A_WORD_RE = re.compile(r"[\W_]+")
# What the exporter adds to a reply: a folded quote for each search or tool, the links to
# sources in parentheses, the link to a picture it couldn't save or to a file it saved, and a
# list of files at the end. Any other link is part of what the reply says.
_LINK = r"\[(?:\\.|[^\[\]\\\n])*\]"
_TARGET = r"\((?:[^()\n]|\([^()\n]*\))*\)"
_FILE = rf"!?(?:{_LINK}\(files/|\[\[)[^\n]*|⚠️ [^\n]*"
_FILES = rf"^\*\*[^*\n]+:\*\*\n(?:- (?:{_FILE})(?:\n|\Z))+\s*\Z"
# The same after a prompt, where a file that wasn't saved is there by its name alone.
_FILE_RE = re.compile(_FILE)
_PROMPT_FILES_RE = re.compile(r"^\*\*[^*\n]+:\*\*\n((?:- [^\n]*(?:\n|\Z))+)\s*\Z", re.MULTILINE)
_ADDED_RE = re.compile(
    r"^> ?\[![^\n]*(?:\n>[^\n]*)*"
    rf"|\({_LINK}{_TARGET}(?:, {_LINK}{_TARGET})*\)"
    rf"|(?<!!){_LINK}\(files/{_TARGET[2:]}"
    rf"|(?<!!){_LINK}\(<[^>\n]*>\)"
    rf"|{_FILES}",
    re.MULTILINE,
)
_NOTE_RE = re.compile(r" \([^()\n]*\)\Z")  # what it says of a file, after its name
# What it writes in place of a picture that it couldn't save.
_NOT_SAVED_RE = re.compile(r"^[ \t]*\*\[[^\n]*\]\*[ \t]*$", re.MULTILINE)
# The end of a note in an Obsidian vault: a heading, a comment, and the user's own notes.
_OWN_NOTES_RE = re.compile(r"^## [^\n]*\n+%% ai-chat-exporter:keep\b.*\Z", re.MULTILINE | re.DOTALL)
_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)(?:[^\n]|\n(?![ \t]*\n))+?(?<!`)\1(?!`)")
# The list of sources that convoviz itself puts after a reply.
_SOURCES_RE = re.compile(r"\n\nSources: *\Z")
# Letters a reply must have before it can be told from another.
_ENOUGH = 30
# More ways to read two versions than this are not worth following.
_MAX_STATES = 50_000


@dataclass(frozen=True, slots=True)
class _Words:
    """The letters of a part of a reply. ``optional``: the other version may lack them."""

    letters: str
    optional: bool = False


@dataclass(frozen=True, slots=True)
class _Turn[T]:
    """A whole reply, all its messages together, and the prompt before it."""

    prompts: frozenset[str]  # the text of it, in each way it may be read
    parts: list[_Words | T]

    def has_pictures(self) -> bool:
        """Whether there is any picture in it."""
        return any(not isinstance(part, _Words) for part in self.parts)


@dataclass(slots=True)
class _Match:
    """The pictures of two versions of one reply, by how many of its letters come before."""

    wanted: dict[int, list[WebPicture]] = field(default_factory=dict)
    there: dict[int, list[str]] = field(default_factory=dict)
    letters: int = 0  # in all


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

    def pictures(self, conversation: Conversation) -> dict[str, list[Path]]:
        """The files of the conversation's pictures without a page, by ``WebPicture.key``.

        A picture is taken only from a reply that is the same from its first word to its
        last, and only if no other reply is, on either side, and nothing leaves a doubt which
        picture is which. Otherwise it stays missing.
        """
        note = self._notes.get(conversation.id)
        if note is None:
            return {}
        try:
            text = note.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return {}
        texts = _TURN_RE.split(_OWN_NOTES_RE.sub("", text))
        # What is before the first turn is the note's own, and no prompt.
        names = _file_names(conversation)
        prompts = [frozenset({""}), *(_saved_prompt(text, names) for text in texts[1:])]
        turns = [
            _Turn(prompt, _saved_parts(text))
            for prompt, text in zip(prompts, texts[1:], strict=False)
        ]
        saved = [turn for turn in turns if turn.has_pictures()]
        ours = [turn for turn in _replies(conversation) if turn.has_pictures()]
        matches = {
            (i, j): match
            for i, turn in enumerate(ours)
            for j, other in enumerate(saved)
            if (match := _same_reply(turn, other)) is not None
        }
        found: dict[str, list[Path]] = {}
        for (i, j), match in matches.items():
            if sum(i == a or j == b for a, b in matches) == 1:
                found |= _paired(match, note.parent)
        return found


def _markdown_files(folder: Path) -> Iterator[Path]:
    for parent, folders, names in os.walk(folder):
        folders[:] = sorted(f for f in folders if f != "files" and not f.startswith("."))
        yield from (Path(parent, name) for name in sorted(names) if name.endswith(".md"))


def _words(text: str) -> str:
    """The letters and digits of ``text``, without addresses and tags."""
    text = _TAG_RE.sub(" ", _LINK_TARGET_RE.sub("]", html.unescape(text)))
    return _NOT_A_WORD_RE.sub("", text).casefold()


def _prompt(text: str) -> str:
    """The text of a prompt. Only the space in it may differ: "C++" isn't "C#"."""
    return " ".join(text.split())


def _file_names(conversation: Conversation) -> frozenset[str]:
    """The names of all the files in the conversation."""
    names: set[str | None] = set()
    for node in conversation.nodes.values():
        for block in node.message.blocks if node.message else ():
            if isinstance(block, AttachmentBlock):
                names.add(block.attachment.name)
            elif isinstance(block, FileTextBlock):
                names.add(block.name)
    return frozenset(name for name in names if name)


def _saved_prompt(turn: str, names: frozenset[str]) -> frozenset[str]:
    """The text of a saved prompt, and also without the list of its files if it has one."""
    texts = {_prompt(turn)}
    if match := _PROMPT_FILES_RE.search(turn):
        items = [line.removeprefix("- ") for line in match[1].splitlines()]
        if all(_FILE_RE.fullmatch(i) or i in names or _NOTE_RE.sub("", i) in names for i in items):
            texts.add(_prompt(turn[: match.start()]))
    return frozenset(texts)


def _saved_parts(turn: str) -> list[_Words | str]:
    """The words of a saved reply, and the file of each web picture where it is.

    A picture that wasn't saved is there as an empty name, so that no other takes its place.
    """
    parts: list[_Words | str] = []

    def add(text: str) -> None:
        position = 0
        for match in _NOT_SAVED_RE.finditer(text):
            add_words(text[position : match.start()])
            parts.append("")
            parts.extend(_some_words(match[0], optional=True))
            position = match.end()
        add_words(text[position:])

    def add_words(text: str) -> None:
        position = 0
        for match in _ADDED_RE.finditer(text):
            parts.extend(_some_words(text[position : match.start()]))
            parts.extend(_some_words(match[0], optional=True))
            position = match.end()
        parts.extend(_some_words(text[position:]))

    # The names of pictures are left out, but not what only looks like one in code.
    position = 0
    for start, end in _code_ranges(turn):
        for match in _IMAGE_RE.finditer(turn, position, start):
            add(turn[position : match.start()])
            if _SAVED_PICTURE_RE.fullmatch(match[1]):
                parts.append(match[1])
            position = match.end()
        add(turn[position:start])
        parts.extend(_some_words(turn[start:end]))
        position = end
    return parts


def _code_ranges(text: str) -> Iterator[tuple[int, int]]:
    """Where code is in ``text``, fenced or inline, and then its end."""
    offset = 0
    for is_code, chunk in split_fenced(text):
        if is_code:
            yield offset, offset + len(chunk)
        else:
            yield from ((offset + m.start(), offset + m.end()) for m in _CODE_RE.finditer(chunk))
        offset += len(chunk)
    yield offset, offset


def _replies(conversation: Conversation) -> Iterator[_Turn[WebPicture]]:
    """Every reply on every branch: all that comes between one prompt and the next."""
    below: dict[str | None, list[Node]] = {}
    for node in conversation.nodes.values():
        below.setdefault(node.parent, []).append(node)

    for first in conversation.nodes.values():
        above = conversation.nodes.get(first.parent or "")
        if above is not None and not _is_prompt(above):
            continue
        prompt = frozenset({_prompt(above.message.text) if above and above.message else ""})
        paths: list[tuple[Node, ...]] = [] if _is_prompt(first) else [(first,)]
        while paths:
            path = paths.pop()
            after = below.get(path[-1].id, [])
            paths += [(*path, node) for node in after if not _is_prompt(node)]
            if not after or any(map(_is_prompt, after)):
                parts = [part for n in path if n.message for part in _our_parts(n.message)]
                yield _Turn(prompt, parts)


def _is_prompt(node: Node) -> bool:
    return node.message is not None and node.message.role == "user"


def _our_parts(message: Message) -> Iterator[_Words | WebPicture]:
    for block in message.blocks:
        if isinstance(block, DrawingBlock):
            yield from _some_words(block.caption, optional=True)
        elif isinstance(block, DocumentBlock):
            yield from _some_words(block.content, optional=True)
        elif isinstance(block, (ReasoningBlock, TextBlock)):
            # The exporter may leave out what was said in the reasoning panel.
            optional = isinstance(block, ReasoningBlock)
            position = 0
            for group in block.pictures:
                before = strip_citations(block.text[position : group.start])
                yield from _some_words(before, optional=optional)
                if group.pictures[0].link:
                    yield from _some_words(group.text, optional=True)
                else:
                    yield group.pictures[0]
                position = group.end
            rest = _SOURCES_RE.sub("", strip_citations(block.text[position:]))
            yield from _some_words(rest, optional=optional)


def _some_words(text: str, *, optional: bool = False) -> Iterator[_Words]:
    if letters := _words(text):
        yield _Words(letters, optional)


# How far two versions of a reply were read: the part of each, and the letters of it.
type _State = tuple[int, int, int, int]


def _steps(ours: _Turn[WebPicture], saved: _Turn[str], state: _State) -> list[_State]:
    """Where reading can go on from ``state``."""
    i, p, j, q = state
    a = ours.parts[i] if i < len(ours.parts) else None
    b = saved.parts[j] if j < len(saved.parts) else None
    steps: list[_State] = []
    if a is not None and not p and (not isinstance(a, _Words) or a.optional):
        steps.append((i + 1, 0, j, q))
    if b is not None and not q and (not isinstance(b, _Words) or b.optional):
        steps.append((i, p, j + 1, 0))
    if isinstance(a, _Words) and isinstance(b, _Words):
        count = min(len(a.letters) - p, len(b.letters) - q)
        if a.letters[p : p + count] == b.letters[q : q + count]:
            ours_next = (i, p + count) if p + count < len(a.letters) else (i + 1, 0)
            saved_next = (j, q + count) if q + count < len(b.letters) else (j + 1, 0)
            steps.append((*ours_next, *saved_next))
    return steps


def _ways(ours: _Turn[WebPicture], saved: _Turn[str]) -> set[_State]:
    """Every state on a way to read both versions to their end; none if there is no way."""
    end = (len(ours.parts), 0, len(saved.parts), 0)
    before: dict[_State, list[_State]] = {(0, 0, 0, 0): []}
    waiting: list[_State] = [(0, 0, 0, 0)]
    while waiting:
        state = waiting.pop()
        for step in _steps(ours, saved, state):
            if step not in before:
                before[step] = []
                waiting.append(step)
            before[step].append(state)
        if len(before) > _MAX_STATES:
            return set()
    good: set[_State] = set()
    waiting = [end] if end in before else []
    while waiting:
        state = waiting.pop()
        if state not in good:
            good.add(state)
            waiting += before[state]
    return good


def _same_reply(ours: _Turn[WebPicture], saved: _Turn[str]) -> _Match | None:
    """Where the pictures of both are, or None unless both are the same reply.

    Every word must be the same, in the same order. Only what one side is known to add or
    to leave out may be missing on the other. If that can be read in two ways that put a
    picture in different places, neither is taken.
    """
    if not ours.prompts & saved.prompts:
        return None
    # How many letters that no version may lack come before each part of ours.
    sure = [isinstance(part, _Words) and not part.optional for part in ours.parts]
    lengths = (len(part.letters) if isinstance(part, _Words) else 0 for part in ours.parts)
    before = [0, *itertools.accumulate(n * s for n, s in zip(lengths, sure, strict=True))]
    if before[-1] < _ENOUGH or not (ways := _ways(ours, saved)):
        return None
    places: dict[int, int] = {}
    for i, p, j, _ in ways:
        if j < len(saved.parts) and isinstance(saved.parts[j], str):
            place = before[i] + (p if p and sure[i] else 0)
            if places.setdefault(j, place) != place:
                return None
    match = _Match(letters=before[-1])
    for number, part in enumerate(ours.parts):
        if isinstance(part, WebPicture):
            match.wanted.setdefault(before[number], []).append(part)
    for number, part in enumerate(saved.parts):
        if isinstance(part, str):
            match.there.setdefault(places[number], []).append(part)
    return match


def _paired(match: _Match, folder: Path) -> dict[str, list[Path]]:
    """The files of the pictures that are in the same place in both."""
    there = match.there
    # The exporter puts every picture that it can't place after all the words, also those the
    # reply never shows. So one at the end says nothing about where it belongs, unless it can
    # only be for the one place there is.
    if len(match.wanted) == 1 and list(there) == [match.letters]:
        there = dict(zip(match.wanted, there.values(), strict=True))
    else:
        there = {place: files for place, files in there.items() if place != match.letters}
    found: dict[str, list[Path]] = {}
    for place, wanted in match.wanted.items():
        files = [folder / file for file in there.get(place, [])]
        if not files or not all(map(_kind, files)):
            continue
        if len(wanted) == 1 and wanted[0].several:
            found[wanted[0].key] = files
        elif len(wanted) == len(files) and not any(p.several for p in wanted):
            found |= {p.key: [file] for p, file in zip(wanted, files, strict=True)}
    return found
