"""Pictures from the web that ChatGPT showed, which an export only points to.

A ChatGPT export has no such picture in it. Older replies have the address of OpenAI's copy,
which can be downloaded for as long as OpenAI keeps it. Newer replies have only the words
that were searched for: those pictures can be taken from the chat as the browser extension
AI Chat Exporter saved it.

Nothing is downloaded unless the user asks for it, and then only from OpenAI's picture host.
The sites the pictures come from are never contacted.

To use a saved chat, a reply in it has to be recognized as the one in the export. The two
are never quite the same: the export has captions and reasoning that the extension may leave
out, and the extension adds links to sources and lists of files. So both are read side by
side, and only such parts may be missing on one side.

A picture that is missing can be seen to be missing. A wrong one looks just as good as the
right one, and nobody would compare it with the chat. So wherever there is a doubt, no
picture is taken.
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
from pathlib import Path, PurePath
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

    from convoviz.diagnostics import Diagnostics
    from convoviz.model import Conversation, Message, Node

# The folder beside a note, and the only host that is ever contacted.
PICTURES_DIR = "web-pictures"
PICTURE_HOST = "images.openai.com"
# What a file must be to count as a picture, by its first bytes and not by its name. SVG
# isn't among them, since it could run or load something when it is opened.
_EXTENSIONS = frozenset({".png", ".jpg", ".gif", ".webp", ".avif"})
# Far more than OpenAI's copies have; it keeps one answer from filling the memory.
_MAX_BYTES = 20 * 1024 * 1024
_TIMEOUT_SECONDS = 20  # without any answer
# For one picture, however steadily it comes in. The time is looked at only after some of it
# has arrived, so the last wait may end after it.
_DEADLINE_SECONDS = 60
_CHUNK_BYTES = 64 * 1024
_DOWNLOADS_AT_ONCE = 6
# After this many failures in a row without any answer, the computer is likely offline.
_MAX_FAILURES = 6


def is_picture_address(address: str) -> bool:
    """Tell whether an address is on OpenAI's picture host, over HTTPS and without a login.

    This is the one check that keeps the promise not to contact any other site. It is made
    when the export is read, before each download, and for every redirect. It compares the
    whole name of the host: an address such as ``images.openai.com.example.org`` only starts
    like it.

    Args:
        address: Any text, since it comes from the export or from an answer.

    Returns:
        True if it may be downloaded. False also for an address that can't be read.
    """
    try:
        parts = urlsplit(address)
        # Reading it raises an error if it is no number, so it has to be in here.
        port = parts.port
    except ValueError:
        return False
    host_only = parts.username is None and parts.password is None and port in (None, 443)
    return parts.scheme == "https" and parts.hostname == PICTURE_HOST and host_only


class _SameHost(urllib.request.HTTPRedirectHandler):
    """Refuses to follow a redirect to any other host.

    By default, a redirect is followed wherever it leads. So the host that was checked could
    send convoviz on to a site that would then know about the user.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Allow a redirect only to the picture host.

        The arguments are those of ``urllib``. None makes ``urllib`` stop with an
        ``HTTPError``.
        """
        if not is_picture_address(newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(address: str) -> bytes:
    """Download one picture from OpenAI's copies.

    Args:
        address: Where it is.

    Returns:
        The bytes of the answer, complete, but not yet known to be a picture.

    Raises:
        OSError: If the address is not on the picture host, the host can't be reached, or
            the answer is too large, cut off or too slow. ``HTTPError``, for an answer such
            as "not found", is one of these.
        ValueError: If the address can't be used at all.
        HTTPException: If the answer breaks off or isn't proper HTTP, or if the address has
            a sign in it that isn't allowed, such as a space. This is no ``OSError``.
    """
    if not is_picture_address(address):
        raise OSError("not on OpenAI's picture host")
    request = urllib.request.Request(address, headers={"User-Agent": "convoviz"})  # noqa: S310 - checked above
    opener = urllib.request.build_opener(_SameHost)
    deadline = time.monotonic() + _DEADLINE_SECONDS
    with opener.open(request, timeout=_TIMEOUT_SECONDS) as response:
        return _received(response, deadline)


def _received(response: HTTPResponse, deadline: float) -> bytes:
    """Read an answer within the size limit and the deadline.

    The connection's timeout starts again with every bit of data, so the whole time is
    limited too.

    Args:
        response: The answer, whose headers were read.
        deadline: When to give up, on the clock of ``time.monotonic``.

    Returns:
        All of its data.

    Raises:
        OSError: If it is too large, or shorter than it said. Half a picture would be saved
            as if it were the whole one, and never be fetched again. ``TimeoutError``, for
            one that is too slow, is one of these.
        HTTPException: If an answer that is sent in chunks breaks off.
    """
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
    """Finds the web pictures of conversations: saved before, by the extension, or online.

    One object serves a whole run. It remembers what is in the folders, and whether the host
    could be reached, so that a folder is listed once and a host that is out of reach is
    soon left alone.

    Attributes:
        diagnostics: Receives the counts of pictures and a warning if the host can't be
            reached.
        online: Whether pictures may be downloaded.
        saved: The chats that the extension saved, if there is a folder of them.
        fetch: Gets the data at an address, or raises an error as ``download`` does.
            Replaced in tests, which must never go online.
    """

    def __init__(
        self,
        diagnostics: Diagnostics,
        *,
        online: bool = False,
        saved_chats: Path | None = None,
        fetch: Callable[[str], bytes] = download,
    ) -> None:
        """Read which saved chats there are; nothing is downloaded yet.

        ``saved_chats`` is the folder with them, or None. The other arguments are those of
        the class.
        """
        self.diagnostics = diagnostics
        self.online = online
        self.saved = SavedChats(saved_chats) if saved_chats else None
        self.fetch = fetch
        # How many downloads in a row had no answer, and whether the user was told.
        self._failures = 0
        self._gave_up = False
        # What is in each folder of pictures that was looked at.
        self._folders: dict[Path, dict[str, list[Path]]] = {}

    @property
    def wanted(self) -> bool:
        """Whether the user asked for web pictures in this run.

        Without that, those that are saved already are still shown, but none is counted as
        missing.
        """
        return self.online or self.saved is not None

    def files(
        self, conversation: Conversation, folders: list[Path]
    ) -> Iterator[tuple[str, str, bytes | Path]]:
        """Find the pictures of a conversation that can be had, wherever they are.

        A picture that is already beside a note in ``folders`` is used as it is, also when
        nothing was asked for in this run, so that it stays after its address stops working.
        After that come the saved chats, and only what is still missing is downloaded.

        The caller has to save each picture before asking for the next. Only a few downloads
        are in memory at once, and a chat can have hundreds. A picture that is a file
        already comes as its path, and only its first bytes are read here, to see what kind
        it is.

        Args:
            conversation: The chat.
            folders: The folders where its note is or was, the best one first.

        Yields:
            The ``key`` of the picture, its path from the note, and its data or the file
            that has it. A picture that stands for several comes once for each.
        """
        pictures = {p.key: p for m in all_messages(conversation) for p in _pictures(m)}
        if not pictures:
            return
        found: dict[str, list[Path]] = {}
        for key in pictures:
            # A search that showed several pictures has a file for each, numbered from 0.
            # They are taken up to the first number that isn't there. The files are looked
            # up only as they are needed.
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
                # An answer that is no picture, such as a page with an error, is not saved.
                if (extension := sniff_extension(data[:16])) in _EXTENSIONS:
                    shown[key] += 1
                    yield key, _path(conversation, pictures[key], 0, extension), data
        if self.wanted:
            self.diagnostics.count("web_pictures", shown.total())
            self.diagnostics.count("missing_web_pictures", len(pictures) - len(shown))

    def _already_there(self, folders: list[Path], identity: str) -> Path | None:
        """Find the file of a picture beside the notes in some folders.

        Many notes share a folder, so each is listed only once in a run. What the run adds
        later isn't in the list, but that is only for notes that are done.

        Args:
            folders: Where to look. An earlier one wins, but not with a file that can't be
                read or isn't a picture: a damaged file must not hide a good copy.
            identity: Which picture it is, from ``_identity``.

        Returns:
            The file, or None if there is none.
        """
        for folder in folders:
            if folder not in self._folders:
                self._folders[folder] = _by_identity(folder / PICTURES_DIR)
            for path in self._folders[folder].get(identity, ()):
                if _kind(path):
                    return path
        return None

    def _downloaded(self, pictures: list[WebPicture]) -> Iterator[tuple[str, bytes]]:
        """Download pictures in small groups, and stop once the host seems to be out of reach.

        The groups are what keeps few pictures in memory, and what makes stopping possible:
        without a connection, a chat with 200 pictures would otherwise wait for 200
        failures.

        Args:
            pictures: Those that are still missing. One without an address is skipped.

        Yields:
            The ``key`` and the data of each that could be had, in their order.
        """
        waiting = [(p.key, p.address) for p in pictures if p.address]
        with ThreadPoolExecutor(_DOWNLOADS_AT_ONCE) as pool:
            while waiting and self._failures < _MAX_FAILURES:
                now, waiting = waiting[:_DOWNLOADS_AT_ONCE], waiting[_DOWNLOADS_AT_ONCE:]
                results = pool.map(self._try, [address for _, address in now])
                for (key, _), (data, answered) in zip(now, results, strict=True):
                    # Any answer shows that there is a connection, also "not found".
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
        """Try one download, in a thread of its own.

        A download that fails must not end the run, so the errors that ``download`` raises
        are caught here. The picture then stays missing.

        Args:
            address: Where the picture is.

        Returns:
            Its data or None, and whether the host answered. An answer that was too large,
            too slow or cut off counts as none.
        """
        try:
            return self.fetch(address), True
        except urllib.error.HTTPError as exc:
            exc.close()
            return None, True
        except (OSError, ValueError, HTTPException):
            return None, False


def _pictures(message: Message) -> list[WebPicture]:
    """List the web pictures of a message in their order.

    These are the ones in its answers and in its reasoning panels.
    """
    return [
        picture
        for block in message.blocks
        if isinstance(block, (ReasoningBlock, TextBlock))
        for group in block.pictures
        for picture in group.pictures
    ]


# The part of a picture's file name that says which picture it is, whatever its title. A
# number after it, as for a second copy of a file, doesn't change that.
_IDENTITY_RE = re.compile(r"\(([^()]*-[0-9a-f]{8})\)(?: \(\d+\))?$")


def _identity(conversation: Conversation, key: str, number: int = 0) -> str:
    """Make the short code that says which picture of which chat a file has.

    The title isn't part of it. A later export may give the picture another one, and the
    saved file may be the only copy left.

    Args:
        conversation: The chat.
        key: The picture's ``key``.
        number: Which one it is if the picture stands for several, from 0.

    Returns:
        The first 8 characters of the chat's id without hyphens, a hyphen, and the first 8
        hex digits of the SHA-256 of the key. From the second picture on, ``#1``, ``#2`` and
        so on is added to the key.
    """
    if number:
        key = f"{key}#{number}"
    digest = hashlib.sha256(key.encode("utf-8", "replace")).hexdigest()[:8]
    return f"{conversation.id.replace('-', '')[:8]}-{digest}"


def picture_identity(path: PurePath) -> str | None:
    """Read from its name which picture a file is.

    The writer uses this too, to recognize a picture whose title has changed.

    Args:
        path: A file in a ``web-pictures`` folder.

    Returns:
        The code that ``_identity`` made, or None if the name has none, as for a file of the
        user's.
    """
    match = _IDENTITY_RE.search(path.stem)
    return match[1] if match else None


def _path(conversation: Conversation, picture: WebPicture, number: int, extension: str) -> str:
    """Say where a picture goes, from the note.

    Args:
        conversation: The chat.
        picture: The picture, whose title makes the name readable.
        number: Which one it is if the picture stands for several, from 0.
        extension: What its content asks for, with the dot.

    Returns:
        A path with forward slashes, the same on every run for the same title and kind of
        file.
    """
    stem = safe_stem(picture.title, fallback="Picture", max_bytes=80)
    name = f"{stem} ({_identity(conversation, picture.key, number)}){extension}"
    return f"{PICTURES_DIR}/{name}"


def _by_identity(folder: Path) -> dict[str, list[Path]]:
    """List the files in a folder of pictures by which picture each one is.

    Args:
        folder: The folder, which may not be there.

    Returns:
        The files for each code, sorted by name so that every run finds the same one first.
        Files without a code are left out. Nothing if the folder can't be read.
    """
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
    """Tell what kind of picture a file really is.

    This is the extension that its first bytes ask for, or nothing if it is no picture or
    can't be read.
    """
    try:
        with path.open("rb") as file:
            extension = sniff_extension(file.read(16))
    except OSError:
        return ""
    return extension if extension in _EXTENSIONS else ""


# ------------------------------------------------------- chats saved by the extension

# The property at the top of a saved chat with the id of the conversation, and the heading
# above each prompt and each reply, which has the time in it. The limits in the patterns
# below keep a broken note from being read over and over.
_CHAT_ID_RE = re.compile(r'^conversation_id:\s*"?([\w-]+)"?\s*$', re.MULTILINE)
_TURN_RE = re.compile(r"^## .+ · \d{4}-\d\d-\d\d \d\d:\d\d\s*$", re.MULTILINE)
_IMAGE_RE = re.compile(r"!\[(?:\\.|[^\]\\\n]){0,2000}\]\(([^)\n]{0,2000})\)")
# How the extension calls the web pictures it saved, from the note.
_SAVED_PICTURE_RE = re.compile(r"files/web-image-\d{1,6}\.[a-z]{3,4}")
_LINK_TARGET_RE = re.compile(r"\]\([^)\n]{0,2000}\)")  # longer than any address
# Tags, signs and spaces are written differently in the two versions, so they never count.
_TAG_RE = re.compile(r"<[^<>]*>")
_NOT_A_WORD_RE = re.compile(r"[\W_]+")
# What the exporter adds to a reply: a folded quote for each search or tool, the links to
# sources in parentheses, the link to a picture it couldn't save or to a file it saved, and a
# list of files at the end. Any other link is part of what the reply says.
# The words of a link, then its address, which can have one pair of parentheses in it.
_LINK = r"\[(?:\\.|[^\[\]\\\n])*\]"
_TARGET = r"\((?:[^()\n]|\([^()\n]*\))*\)"
# An entry in the list of files: a link to one, also in Obsidian's form, or what the
# extension says of one it couldn't save. The list has a bold line above it and ends the
# reply.
_FILE = rf"!?(?:{_LINK}\(files/|\[\[)[^\n]*|⚠️ [^\n]*"
_FILES = rf"^\*\*[^*\n]+:\*\*\n(?:- (?:{_FILE})(?:\n|\Z))+\s*\Z"
# The same after a prompt, where a file that wasn't saved is there by its name alone. The
# groups are the three places where its name can be.
_FILE_RE = re.compile(
    r"!?\[(?P<label>(?:\\.|[^\[\]\\\n])*)\]\(files/[^\n]*"
    r"|!?\[\[(?P<wiki>[^\]|\n]*)[^\n]*|⚠️ (?P<failed>[^\n]*?)(?: — [^\n]*)?"
)
_ESCAPED_RE = re.compile(r"\\(.)")
# What could be such a list after a prompt. Each line can be read in one way only: with two,
# every further line would double the time it takes to find that a text doesn't fit.
_PROMPT_FILES_RE = re.compile(r"^\*\*[^*\n]+:\*\*\n((?:- [^\n]*(?:\n|\Z))+)\s*\Z", re.MULTILINE)
# All that the extension may have added inside a reply, in the order of the comment above.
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
# Inline code, which ends with its paragraph at the latest.
_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)(?:[^\n]|\n(?![ \t]*\n))+?(?<!`)\1(?!`)")
# The list of sources that convoviz itself puts after a reply.
_SOURCES_RE = re.compile(r"\n\nSources: *\Z")
# From this many letters on, the exporter may have cut the name of a file.
_LONG_NAME = 40
# Letters a reply must have before it can be told from another.
_ENOUGH = 30
# More ways to read two versions than this are not worth following.
_MAX_STATES = 50_000


@dataclass(frozen=True, slots=True)
class _Words:
    """The letters of a part of a reply, without spaces and signs.

    Attributes:
        letters: Letters and digits in one row, in small letters. Never empty.
        optional: Whether the other version may lack them. All of them or none: half a
            caption is not left out.
    """

    letters: str
    optional: bool = False


@dataclass(frozen=True, slots=True)
class _Prompt:
    """What was asked: the text, and the names of the files that came with it.

    In a saved chat the files are a list at the end of the text, and it can't be known for
    certain whether the user typed that list. So both readings are kept until they are
    compared.

    Attributes:
        text: The whole text, with single spaces.
        files: From the export, the names of the files, empty for one without a name. From a
            saved chat, the lines of what may be the list.
        without_list: The text before what may be the list, or None if there is none.
    """

    text: str
    files: tuple[str, ...] = ()
    without_list: str | None = None


@dataclass(frozen=True, slots=True)
class _Turn[T]:
    """A whole reply, all its messages together, and the prompt before it.

    The extension writes everything between two prompts as one reply, so the messages of the
    export are put together in the same way.

    Attributes:
        prompt: What it answers.
        parts: Its words and its pictures in their order. A picture is a :class:`WebPicture`
            in a reply of the export, and the name of a file in a saved one.
    """

    prompt: _Prompt
    parts: list[_Words | T]

    def has_pictures(self) -> bool:
        """Tell whether there is any picture in it, as only such a reply is worth comparing.

        Returns:
            True for a picture that is wanted, for a saved one, and for one that couldn't be
            saved.
        """
        return any(not isinstance(part, _Words) for part in self.parts)


@dataclass(slots=True)
class _Match:
    """The pictures of two versions of one reply, by how many letters of both come before.

    That number says where a picture is, and is the same in both versions, whatever else
    they add or leave out. Pictures without words between them have the same one.

    Attributes:
        wanted: The pictures that the export names, by their place.
        there: The files of the saved chat, by their place. Empty for one that wasn't saved.
        letters: How many letters both have in all, which is the place after the last word.
    """

    wanted: dict[int, list[WebPicture]] = field(default_factory=dict)
    there: dict[int, list[str]] = field(default_factory=dict)
    letters: int = 0


class SavedChats:
    """Chats that AI Chat Exporter saved: a folder each, with a note and ``files/``.

    When this is made, the notes are read to find the ids in them. A chat is taken apart
    once its conversation is asked for.
    """

    def __init__(self, folder: Path) -> None:
        """Find the saved chats in a folder and everything below it.

        Args:
            folder: Where the user keeps them. A note counts only if it starts with ``---``
                and shows a picture named ``files/web-image-…``. If a chat has several such
                notes, the one whose file was changed last is used.
        """
        self._notes: dict[str, Path] = {}
        newest: dict[str, float] = {}
        # A file that can't be read is passed over. The others are still of use.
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
        """Find the files of a conversation's pictures that the export gives no page for.

        A picture is taken only from a reply that is the same from its first word to its
        last, apart from what one version is known to add or leave out, and only if no other
        reply is, on either side, and nothing leaves a doubt which picture is which.
        Otherwise it stays missing.

        Args:
            conversation: The chat as the export has it, with all its branches.

        Returns:
            The files for each ``WebPicture.key``, more than one if it stands for several.
            Nothing if the chat wasn't saved or can't be read.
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
        prompts = [_Prompt(""), *map(_saved_prompt, texts[1:])]
        # Prompts and replies have the same kind of heading, so each text is taken as a
        # reply to the one before it. A prompt taken for a reply does no harm: it has no web
        # pictures, so it is left out.
        turns = [
            _Turn(prompt, _saved_parts(text))
            for prompt, text in zip(prompts, texts[1:], strict=False)
        ]
        saved = [turn for turn in turns if turn.has_pictures()]
        replies = list(_replies(conversation))
        asked = {turn.prompt.text for turn in replies}
        ours = [turn for turn in replies if turn.has_pictures()]
        matches = {
            (i, j): match
            for i, turn in enumerate(ours)
            for j, other in enumerate(saved)
            if _is_same_prompt(turn.prompt, other.prompt, asked)
            and (match := _same_reply(turn, other)) is not None
        }
        found: dict[str, list[Path]] = {}
        for (i, j), match in matches.items():
            # Counts the matches that share a reply with this one. The only one allowed is
            # itself.
            if sum(i == a or j == b for a, b in matches) == 1:
                found |= _paired(match, note.parent)
        return found


def _markdown_files(folder: Path) -> Iterator[Path]:
    """Find all notes in a folder and below it.

    Args:
        folder: Where to start.

    Yields:
        The path of each, always in the same order.
    """
    for parent, folders, names in os.walk(folder):
        # Changing the list in place tells ``os.walk`` where to go on. A folder of a chat's
        # files has no notes of its own, and hidden ones belong to other programs.
        folders[:] = sorted(f for f in folders if f != "files" and not f.startswith("."))
        yield from (Path(parent, name) for name in sorted(names) if name.endswith(".md"))


def _words(text: str) -> str:
    """Reduce a text to what both versions write in the same way.

    Args:
        text: A part of a reply, with or without Markdown.

    Returns:
        Its letters and digits in small letters. The words of a link stay, since they can be
        the only difference between two replies, and its address goes.
    """
    text = _TAG_RE.sub(" ", _LINK_TARGET_RE.sub("]", html.unescape(text)))
    return _NOT_A_WORD_RE.sub("", text).casefold()


def _prompt(text: str) -> str:
    """Prepare the text of a prompt to be compared: with single spaces and none around it.

    Prompts are short, so a sign can make all the difference: "C++" isn't "C#". Only the
    space in them may differ.
    """
    return " ".join(text.split())


def _our_prompt(message: Message | None) -> _Prompt:
    """Read a prompt of the export.

    Args:
        message: The user's message, or None if nothing was asked before the reply.

    Returns:
        Its text and the names of the files that came with it.
    """
    if message is None:
        return _Prompt("")
    files: list[str] = []
    for block in message.blocks:
        if isinstance(block, AttachmentBlock):
            files.append(block.attachment.name or "")
        elif isinstance(block, FileTextBlock):
            files.append(block.name or "")
    return _Prompt(_prompt(message.text), tuple(files))


def _saved_prompt(turn: str) -> _Prompt:
    """Read a prompt of a saved chat.

    Args:
        turn: All that is below its heading.

    Returns:
        Its text with and without what may be the extension's list of files.
    """
    if not (match := _PROMPT_FILES_RE.search(turn)):
        return _Prompt(_prompt(turn))
    items = tuple(line.removeprefix("- ") for line in match[1].splitlines())
    return _Prompt(_prompt(turn), items, _prompt(turn[: match.start()]))


def _is_same_prompt(ours: _Prompt, saved: _Prompt, asked: set[str]) -> bool:
    """Tell whether two prompts are the same.

    A list at the end of the saved one may be left out only if it can't be the user's own:
    this very prompt came with files, the list names no others, and nobody typed it.

    Args:
        ours: The prompt in the export.
        saved: The one in the saved chat.
        asked: The text of every prompt in the export. If one of them has the list in its
            text, it was typed.

    Returns:
        True if they are the same.
    """
    if ours.text == saved.text:
        return True
    if ours.text != saved.without_list or saved.text in asked:
        return False
    if len(saved.files) > len(ours.files):
        return False
    return all(any(_is_same_file(item, name) for name in ours.files) for item in saved.files)


def _is_same_file(item: str, name: str) -> bool:
    """Tell whether a line of a saved list is about a certain file of the export.

    The extension changes what a file name can't have, numbers a second file of the same
    name, cuts a long one, and may save another kind of file. So the letters of it are
    compared.

    Args:
        item: The line, without its dash.
        name: What the export calls the file. Empty for a picture without a name.

    Returns:
        True if it can be that file.
    """
    if item in (name, f"{name}{(_NOTE_RE.search(item) or [''])[0]}"):
        return True
    if not (match := _FILE_RE.fullmatch(item)):
        return False
    if not name:
        return True  # an export doesn't name every picture
    # The label can be a path, and has backslashes before some signs. Only the name is
    # wanted.
    saved = html.unescape(match["label"] or match["wiki"] or match["failed"])
    saved = _ESCAPED_RE.sub(r"\1", saved).rpartition("/")[2]
    whole, short = _words(name), _words(PurePath(name).stem)
    # With and without its extension, because that may differ on either side.
    for one in (saved, PurePath(saved).stem):
        letters = _words(re.sub(r" \(\d+\)$", "", one))
        cut = len(letters) >= _LONG_NAME and whole.startswith(letters)
        if letters and (letters in (whole, short) or cut):
            return True
    return False


def _saved_parts(turn: str) -> list[_Words | str]:
    """Split a saved reply into its words and its web pictures.

    What the extension is known to add becomes optional words. A picture that it couldn't
    save is there as an empty name, so that no other takes its place. All other pictures are
    left out, with their descriptions: they are files of the chat and not from the web.

    Args:
        turn: All that is below the heading of the reply.

    Returns:
        Words and names of files, in the order of the reply.
    """
    parts: list[_Words | str] = []

    def add(text: str) -> None:
        """Add a text that has no pictures.

        Where the extension says that it couldn't save one, an empty name is added.
        """
        position = 0
        for match in _NOT_SAVED_RE.finditer(text):
            add_words(text[position : match.start()])
            parts.append("")
            parts.extend(_some_words(match[0], optional=True))
            position = match.end()
        add_words(text[position:])

    def add_words(text: str) -> None:
        """Add the words of a text without any picture.

        Those that the extension wrote are added as optional ones.
        """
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
    """Find the code in a saved reply.

    Args:
        text: The reply.

    Yields:
        Where each piece of code starts and ends, in order. At last an empty one at the end
        of the text, so that the caller also gets to what is behind the last code.
    """
    offset = 0
    for is_code, chunk in split_fenced(text):
        if is_code:
            yield offset, offset + len(chunk)
        else:
            yield from ((offset + m.start(), offset + m.end()) for m in _CODE_RE.finditer(chunk))
        offset += len(chunk)
    yield offset, offset


def _replies(conversation: Conversation) -> Iterator[_Turn[WebPicture]]:
    """Put together every reply on every branch of a conversation.

    A saved chat has only the branch that was open. Which one that was isn't known, so every
    way through the tree from one prompt to the next is a reply of its own.

    Args:
        conversation: The chat as the export has it.

    Yields:
        Each reply with its prompt, also those that end where the chat ends.
    """
    below: dict[str | None, list[Node]] = {}
    for node in conversation.nodes.values():
        below.setdefault(node.parent, []).append(node)

    for first in conversation.nodes.values():
        # Only the first message after a prompt, or after nothing, starts a reply.
        above = conversation.nodes.get(first.parent or "")
        if above is not None and not _is_prompt(above):
            continue
        prompt = _our_prompt(above.message if above else None)
        paths: list[tuple[Node, ...]] = [] if _is_prompt(first) else [(first,)]
        # Every way down to the next prompt or the end is followed. The list holds the ways
        # that are not finished.
        while paths:
            path = paths.pop()
            after = below.get(path[-1].id, [])
            paths += [(*path, node) for node in after if not _is_prompt(node)]
            if not after or any(map(_is_prompt, after)):
                parts = [part for n in path if n.message for part in _our_parts(n.message)]
                yield _Turn(prompt, parts)


def _is_prompt(node: Node) -> bool:
    """Tell whether a node of the tree has a message, and one that the user said."""
    return node.message is not None and node.message.role == "user"


def _our_parts(message: Message) -> Iterator[_Words | WebPicture]:
    """Split a message of the export into words and pictures, like ``_saved_parts``.

    Captions, documents and the reasoning panel are optional words, since the extension may
    leave them out or write them in another way. The line "Sources:" that convoviz adds at
    the end is removed. All other blocks, such as code of tools and their output, quotes,
    notices, lists of pages and attachments, give nothing at all.

    Args:
        message: A message of the reply.

    Yields:
        Its words, and each group of pictures that the export has only a search for. A group
        with links has pages, and doesn't need a saved chat: its links are optional words.
    """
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
    """Make one part of the letters of a text, or none if it has no letters.

    ``optional`` says that the other version may lack it.
    """
    if letters := _words(text):
        yield _Words(letters, optional)


# How far two versions of a reply were read: the part of each, and the letters of it.
type _State = tuple[int, int, int, int]


def _steps(ours: _Turn[WebPicture], saved: _Turn[str], state: _State) -> list[_State]:
    """Find where reading can go on from a state.

    There are up to three ways: leave out an optional part or a picture of one version, the
    same for the other, or read letters that are the same in both. Leaving out is possible
    only at the start of a part.

    Args:
        ours: The reply in the export.
        saved: The one in the saved chat.
        state: How far both were read.

    Returns:
        The states that can come next; none if the letters differ and nothing can be left
        out, or if both were read to their end.
    """
    i, p, j, q = state
    a = ours.parts[i] if i < len(ours.parts) else None
    b = saved.parts[j] if j < len(saved.parts) else None
    steps: list[_State] = []
    if a is not None and not p and (not isinstance(a, _Words) or a.optional):
        steps.append((i + 1, 0, j, q))
    if b is not None and not q and (not isinstance(b, _Words) or b.optional):
        steps.append((i, p, j + 1, 0))
    if isinstance(a, _Words) and isinstance(b, _Words):
        # As many letters as both parts still have. A part of one version can go on into the
        # next one of the other.
        count = min(len(a.letters) - p, len(b.letters) - q)
        if a.letters[p : p + count] == b.letters[q : q + count]:
            ours_next = (i, p + count) if p + count < len(a.letters) else (i + 1, 0)
            saved_next = (j, q + count) if q + count < len(b.letters) else (j + 1, 0)
            steps.append((*ours_next, *saved_next))
    return steps


def _ways(ours: _Turn[WebPicture], saved: _Turn[str]) -> dict[_State, int]:
    """Find the best ways to read both versions to their end.

    The best ways find the most letters in both, also of what one may lack: words that both
    have say on which side of them a picture is. Taking the first way that works would skip
    such words, and could put a picture on the wrong side of a caption.

    Args:
        ours: The reply in the export.
        saved: The one in the saved chat.

    Returns:
        Every state on a best way, and the letters before it. Nothing if the versions
        differ, or if there are so many states that it isn't worth it. The pictures then
        stay missing.
    """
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
            return {}
    if end not in before:
        return {}
    letters: dict[_State, int] = {}
    for state in sorted(before):  # so that each comes after all those before it
        found = (letters[last] + _letters_between(ours, last, state) for last in before[state])
        letters[state] = max(found, default=0)
    good: dict[_State, int] = {}
    waiting = [end]
    while waiting:
        state = waiting.pop()
        if state not in good:
            good[state] = letters[state]
            waiting += [
                last
                for last in before[state]
                if letters[last] + _letters_between(ours, last, state) == letters[state]
            ]
    return good


def _letters_between(ours: _Turn[WebPicture], state: _State, following: _State) -> int:
    """Count the letters of both versions that one step reads.

    Args:
        ours: The reply in the export.
        state: Where the step starts.
        following: Where it ends.

    Returns:
        The number, 0 if the step left something out.
    """
    i, p, j, q = state
    if following[:2] == (i, p) or following[2:] == (j, q):
        return 0  # it left out a part of one version
    part = ours.parts[i]
    whole = len(part.letters) if isinstance(part, _Words) else 0
    # A 0 in the next state means that the part was read to its end.
    return (following[1] or whole) - p


def _same_reply(ours: _Turn[WebPicture], saved: _Turn[str]) -> _Match | None:
    """Find where the pictures of both are, if both are the same reply.

    Every word must be the same, in the same order. Only what one side is known to add or to
    leave out may be missing on the other. If two equally good ways to read that put a
    picture in different places, none is taken.

    Args:
        ours: The reply in the export.
        saved: The one in the saved chat.

    Returns:
        The pictures of both by their places, or None unless both are surely the same. A
        reply with few letters of its own never is: "Here you go:" says nothing.
    """
    # Letters that no version may lack.
    sure = sum(len(p.letters) for p in ours.parts if isinstance(p, _Words) and not p.optional)
    if sure < _ENOUGH or not (ways := _ways(ours, saved)):
        return None
    wanted: dict[int, int] = {}
    there: dict[int, int] = {}
    # A state in front of a picture says where the picture is, on this way of reading.
    for (i, _, j, _), place in ways.items():
        is_wanted = i < len(ours.parts) and isinstance(ours.parts[i], WebPicture)
        # ``setdefault`` keeps the first place that was found, and any other one is a doubt.
        if is_wanted and wanted.setdefault(i, place) != place:
            return None
        is_there = j < len(saved.parts) and isinstance(saved.parts[j], str)
        if is_there and there.setdefault(j, place) != place:
            return None
    match = _Match(letters=max(ways.values()))
    for number, part in enumerate(ours.parts):
        if isinstance(part, WebPicture):
            match.wanted.setdefault(wanted[number], []).append(part)
    for number, part in enumerate(saved.parts):
        if isinstance(part, str):
            match.there.setdefault(there[number], []).append(part)
    return match


def _paired(match: _Match, folder: Path) -> dict[str, list[Path]]:
    """Pair the pictures that are in the same place in both versions.

    Args:
        match: Where the pictures are.
        folder: The folder of the saved note, from which the names of files count.

    Returns:
        The files by ``WebPicture.key``. A place is left out if any of its files is missing
        or no picture, or if the numbers differ: then it isn't known which one is which.
    """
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
        # One search can have shown several pictures, and then all at this place are its.
        if len(wanted) == 1 and wanted[0].several:
            found[wanted[0].key] = files
        elif len(wanted) == len(files) and not any(p.several for p in wanted):
            found |= {p.key: [file] for p, file in zip(wanted, files, strict=True)}
    return found
