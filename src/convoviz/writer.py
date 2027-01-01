"""Write the Markdown archive, incrementally and without clobbering user edits.

Layout::

    <output>/
      conversations/2026/2026-03-14 Title.md   (layout "month": conversations/2026/03/…)
                                               (date and title joined by ``name_separator``)
      conversations/2026/drawings/…   ChatGPT's drawings, beside the notes that show them
      conversations/2026/web-pictures/…   pictures from the web, if asked for
      attachments/…
      canvas/Title (1a2b3c4d).py   the final version of each ChatGPT Canvas document
      artifacts/Title (1a2b3c4d).html   … and of each Claude artifact or file
      index.md
      Conversations.base
      Custom instructions.md   (when the export recorded any)
      projects/Name.md, projects/Name/doc.md   Claude projects and their knowledge
      Claude memory.md   (when the export has it)
      insights.html
      .convoviz/state.json

``state.json`` remembers, per conversation id, where its note lives and the hash
of what convoviz last wrote there. On a re-run with a newer export:

* unchanged conversations are not touched;
* changed ones are rewritten (and moved if their title changed);
* notes the user edited since are kept unless ``force`` is set;
* notes the user moved or renamed are found again by the ``conversation_id``
  property and updated where they are, never moved back;
* notes the user deleted stay deleted unless ``force`` is set;
* a note carrying a conversation's id but missing from the state (an interrupted
  run, a deleted ``.convoviz`` folder) is adopted rather than duplicated;
* conversations missing from the new export are left alone (exports can be partial).

``index.md``, ``Conversations.base``, ``insights.html`` and the other generated
pages and files are tracked the same way: a copy the user changed, or a file
convoviz didn't create, is left alone. Files generated for a conversation or
project (documents, project pages) remember it as their owner; when the owner
no longer produces one (a renamed document), the old file is removed unless the
user changed it.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import os
import re
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal
from unicodedata import normalize
from urllib.parse import quote

import orjson

from convoviz.assets import AssetStore
from convoviz.fsnames import safe_stem
from convoviz.markdown import escape_inline
from convoviz.pictures import PICTURES_DIR, WebPictures, picture_identity
from convoviz.render import (
    ARTIFACTS_DIR,
    CANVAS_DIR,
    INSTRUCTIONS_PAGE,
    MEMORY_PAGE,
    PROJECTS_DIR,
    document_files,
    drawing_files,
    local_time,
    project_doc_paths,
    project_paths,
    render_conversation,
    render_instructions,
    render_memory,
    render_project,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from convoviz.diagnostics import Diagnostics
    from convoviz.load import LoadedExport
    from convoviz.model import Conversation
    from convoviz.render import RenderOptions

Layout = Literal["year", "month", "flat"]
STATE_DIR = ".convoviz"
STATE_VERSION = 2
CONVERSATIONS_DIR = "conversations"
DEFAULT_NAME_SEPARATOR = " "
# Room for the date, the title (capped at 120 bytes), a duplicate-name suffix and
# the folders, inside Windows' 260-character path limit. A policy, not an OS limit.
MAX_NAME_SEPARATOR_BYTES = 16


@dataclass(slots=True)
class Entry:
    """What convoviz remembers about one written note."""

    path: str  # relative to the output root, POSIX separators
    sha256: str
    title: str
    created: str
    updated: str
    messages: int = 0
    pinned: bool = False  # the user chose this location: never move the note
    deleted: bool = False  # the user deleted the note: don't recreate it

    def to_json(self) -> dict[str, object]:
        """Serializable form."""
        data: dict[str, object] = {
            "path": self.path,
            "sha256": self.sha256,
            "title": self.title,
            "created": self.created,
            "updated": self.updated,
            "messages": self.messages,
        }
        if self.pinned:
            data["pinned"] = True
        if self.deleted:
            data["deleted"] = True
        return data

    @classmethod
    def from_json(cls, data: object) -> Entry | None:
        """Parse a stored entry; None if it is malformed."""
        if not isinstance(data, dict):
            return None
        try:
            return cls(
                path=str(data["path"]),
                sha256=str(data["sha256"]),
                title=str(data.get("title", "")),
                created=str(data.get("created", "")),
                updated=str(data.get("updated", "")),
                messages=int(data.get("messages", 0)),
                pinned=data.get("pinned") is True,
                deleted=data.get("deleted") is True,
            )
        except (KeyError, TypeError, ValueError):
            return None


@dataclass(slots=True)
class State:
    """The ``.convoviz/state.json`` manifest."""

    entries: dict[str, Entry] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)  # managed file -> sha256 written
    # Managed file -> what it was generated from ("conversation:<id>", "project:<id>").
    owners: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, output: Path, diagnostics: Diagnostics) -> State:
        """Read the manifest (an unreadable one is treated as empty)."""
        path = output / STATE_DIR / "state.json"
        if not path.exists():
            return cls()
        try:
            data = orjson.loads(path.read_bytes())
        except (OSError, orjson.JSONDecodeError) as exc:
            diagnostics.warn(f"ignoring unreadable {path}: {exc}")
            return cls()
        state = cls()
        raw = data.get("conversations") if isinstance(data, dict) else None
        for conv_id, value in (raw or {}).items():
            entry = Entry.from_json(value)
            if entry is not None:
                state.entries[str(conv_id)] = entry
        files = data.get("files") if isinstance(data, dict) else None
        for rel, value in (files or {}).items() if isinstance(files, dict) else ():
            if isinstance(value, str):  # version 1: the digest alone
                state.files[str(rel)] = value
            elif isinstance(value, dict) and isinstance(value.get("sha256"), str):
                state.files[str(rel)] = value["sha256"]
                if isinstance(owner := value.get("owner"), str) and owner:
                    state.owners[str(rel)] = owner
        return state

    def save(self, output: Path) -> None:
        """Write the manifest atomically."""
        data = {
            "version": STATE_VERSION,
            "conversations": {k: v.to_json() for k, v in sorted(self.entries.items())},
            "files": {
                rel: {"sha256": digest, **({"owner": o} if (o := self.owners.get(rel)) else {})}
                for rel, digest in sorted(self.files.items())
            },
        }
        _atomic_write(
            output / STATE_DIR / "state.json",
            orjson.dumps(data, option=orjson.OPT_INDENT_2),
        )


@dataclass(slots=True)
class WriteReport:
    """What a run did to the output folder, for the summary at its end.

    Attributes:
        created: Notes written where there was none, also one that the user had deleted.
        updated: Notes written again at the same path.
        moved: Notes that got another path.
        unchanged: Notes that were already right.
        kept_edits: The paths of edited notes that may lack something newer.
        edited_current: How many other edited notes were left alone.
        deleted_skipped: How many notes the user deleted and that were not made again.
        kept_files: Files that were left alone, as the user changed them or made them.
        removed_files: How many files were removed that nothing needs any more.
        without_pictures: The paths of notes that miss a web picture.
        attachments_copied: How many attachments were copied.
        attachments_missing: How many the export doesn't have.
        total_notes: How many notes the archive has now.
    """

    created: int = 0
    updated: int = 0
    moved: int = 0
    unchanged: int = 0
    kept_edits: list[str] = field(default_factory=list)
    edited_current: int = 0
    deleted_skipped: int = 0
    kept_files: list[str] = field(default_factory=list)
    removed_files: int = 0
    without_pictures: list[str] = field(default_factory=list)
    attachments_copied: int = 0
    attachments_missing: int = 0
    total_notes: int = 0


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(path: Path) -> str:
    """Work out the checksum of a file, which is never whole in memory.

    Args:
        path: The file. A picture in the archive can be of any size, as the user may have
            replaced it.

    Returns:
        The same digest that ``_sha`` gives for its content.

    Raises:
        OSError: If it can't be read.
    """
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _same_content(one: Path, other: Path) -> bool:
    """Tell whether two files have the same content.

    Args:
        one: A file.
        other: Another one, or the same.

    Returns:
        False also if either can't be read: a file is only deleted if there surely is a
        copy. The sizes are compared first, since that needs no reading.
    """
    try:
        return one.stat().st_size == other.stat().st_size and _file_sha(one) == _file_sha(other)
    except OSError:
        return False


def _file_identity(path: Path) -> tuple[int, int] | None:
    """Ask the file system which file a path leads to.

    Names aren't enough: case may or may not matter, and a link can lead elsewhere.

    Args:
        path: Any path.

    Returns:
        The disk and the file's number on it, the same for every name of one file. None if
        there is no such file.
    """
    try:
        found = path.stat()
    except OSError:
        return None
    return found.st_dev, found.st_ino


def _atomic_write(path: Path, data: bytes | Path) -> None:
    """Write a file so that it is never half done, even if the run is stopped.

    The content goes into a new file in the same folder, which then takes the place of the
    old one in a single step.

    Args:
        path: Where it goes. Missing folders are made.
        data: The content, or a file to copy it from piece by piece.

    Raises:
        OSError: If it can't be written or read. The old file is still there then, and the
            new one is removed again.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "wb") as handle:
            if isinstance(data, Path):
                with data.open("rb") as file:
                    shutil.copyfileobj(file, handle)
            else:
                handle.write(data)
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def note_path(
    conversation: Conversation,
    layout: Layout,
    options: RenderOptions,
    separator: str = DEFAULT_NAME_SEPARATOR,
) -> str:
    """Preferred relative path of a conversation's note.

    The name is the creation date, ``separator``, then the title as it is, even
    when the title itself starts with a date: the name must show the real title.
    The whole name is NFC-normalized, as titles already are, so separators that
    look the same give the same name.
    """
    created = local_time(conversation.created, options.timezone)
    name = normalize("NFC", f"{created:%Y-%m-%d}{separator}{safe_stem(conversation.title)}.md")
    if layout == "year":
        return f"{CONVERSATIONS_DIR}/{created:%Y}/{name}"
    if layout == "month":
        return f"{CONVERSATIONS_DIR}/{created:%Y}/{created:%m}/{name}"
    return f"{CONVERSATIONS_DIR}/{name}"


def _with_suffix(path: str, conv_id: str) -> str:
    stem, ext = path.rsplit(".", 1)
    return f"{stem} ({conv_id.replace('-', '')[:8]}).{ext}"


def _candidate_paths(path: str, conv_id: str) -> Iterator[str]:
    """The names a note may take, in order: preferred, ID-suffixed, then numbered."""
    yield path
    suffixed = _with_suffix(path, conv_id)
    yield suffixed
    stem, ext = suffixed.rsplit(".", 1)
    for n in itertools.count(2):
        yield f"{stem} ({n}).{ext}"


class Writer:
    """Writes one export into an output folder.

    One object is used for one run. It reads what earlier runs recorded, writes what is new,
    and removes what is no longer needed. What the user changed is kept unless ``force`` is
    set.

    Attributes:
        output: The root of the archive.
        pictures: Finds the web pictures.
        options: What the user chose for the notes.
        diagnostics: Receives errors and warnings.
        layout: How notes are sorted into folders.
        name_separator: What stands between date and title in a name.
        force: Whether what the user changed may be replaced.
        state: What convoviz knows about the files it wrote.
        report: What this run did.
    """

    def __init__(
        self,
        output: Path,
        options: RenderOptions,
        diagnostics: Diagnostics,
        *,
        layout: Layout = "year",
        name_separator: str = DEFAULT_NAME_SEPARATOR,
        force: bool = False,
        pictures: WebPictures | None = None,
    ) -> None:
        """Read what earlier runs recorded; nothing is written yet.

        The arguments are those of the class. ``output`` may not exist yet, and without
        ``pictures`` only those that were saved before are used.
        """
        self.output = output
        self.pictures = pictures or WebPictures(diagnostics)
        self.options = options
        self.diagnostics = diagnostics
        self.layout = layout
        self.name_separator = name_separator
        self.force = force
        self.state = State.load(output, diagnostics)
        self.report = WriteReport()
        self._adopted: dict[str, str] = {}
        self._produced: set[str] = set()  # managed files generated this run
        # What an earlier run wrote, by its name without regard to case.
        self._recorded = {rel.casefold(): rel for rel in self.state.files}
        # Where an earlier run put the web pictures of each owner's note. If the note moves,
        # they are found there and don't have to be downloaded again, which may no longer be
        # possible.
        self._picture_places: dict[str, list[PurePosixPath]] = defaultdict(list)
        for rel, owner in self.state.owners.items():
            if (folder := PurePosixPath(rel).parent).name == PICTURES_DIR:
                self._picture_places[owner].append(folder.parent)
        # Only their files may be removed as outdated. An owner is added when its note is on
        # the disk.
        self._owners_done: set[str] = set()  # owners whose files were all generated

    def write(
        self,
        export: LoadedExport,
        progress: Callable[[Conversation], None] | None = None,
        *,
        extra_files: dict[str, bytes] | None = None,
    ) -> WriteReport:
        """Render every conversation, then refresh the index files and ``extra_files``."""
        self.output.mkdir(parents=True, exist_ok=True)
        assets = AssetStore(self.output, export.assets, self.diagnostics)
        try:
            self._reconcile(export.conversations)
            claimed = self._claimed_paths(export.conversations)
            for conversation in export.conversations:
                try:
                    self._write_one(conversation, claimed, assets)
                except OSError as exc:
                    self.diagnostics.error(f"could not write {conversation.title!r}: {exc}")
                if progress is not None:
                    progress(conversation)
            pages = self._write_account_pages(export)
            self._remove_outdated()
            self._write_managed("index.md", self._index(pages))
            self._write_managed("Conversations.base", _BASE.encode())
            for rel, data in (extra_files or {}).items():
                self._write_managed(rel, data)
        finally:
            # Saved even when interrupted, so a re-run knows which notes are its own.
            self.state.save(self.output)
        self.report.attachments_copied = assets.copied
        self.report.attachments_missing = assets.missing
        self.report.total_notes = sum(not e.deleted for e in self.state.entries.values())
        return self.report

    # ------------------------------------------------------------------ notes

    def _reconcile(self, conversations: list[Conversation]) -> None:
        """Bring the state up to date with what the user did to the notes since."""
        missing: list[tuple[str, Entry]] = []
        for conv_id, entry in self.state.entries.items():
            exists = (self.output / entry.path).exists()
            if entry.deleted and exists:
                entry.deleted = False  # restored by the user
            elif not entry.deleted and not exists:
                missing.append((conv_id, entry))
        unrecorded = [c.id for c in conversations if c.id not in self.state.entries]
        if not missing and not unrecorded:
            return
        found = _find_notes(self.output)
        for conv_id, entry in missing:
            paths = found.get(conv_id)
            if paths:
                entry.path, entry.pinned = paths[0], True  # moved or renamed by the user
            else:
                entry.deleted = True
        for conv_id in unrecorded:
            if conv_id in found:
                self._adopted[conv_id] = found[conv_id][0]

    def _claimed_paths(self, conversations: list[Conversation]) -> dict[str, str]:
        """Assign each conversation a unique path, keeping existing notes where they are."""
        taken: dict[str, str] = {
            e.path.casefold(): cid for cid, e in self.state.entries.items() if not e.deleted
        }
        claimed: dict[str, str] = {}
        for conversation in conversations:
            entry = self.state.entries.get(conversation.id)
            if entry is not None and entry.pinned and not entry.deleted:
                path = entry.path
            elif conversation.id in self._adopted:
                path = self._adopted[conversation.id]
            else:
                preferred = note_path(conversation, self.layout, self.options, self.name_separator)
                path = next(
                    candidate
                    for candidate in _candidate_paths(preferred, conversation.id)
                    if self._is_free(candidate, conversation.id, taken)
                )
            taken[path.casefold()] = conversation.id
            claimed[conversation.id] = path
        return claimed

    def _is_free(self, path: str, conv_id: str, taken: dict[str, str]) -> bool:
        """Whether ``conv_id`` may write ``path``: it owns it, or nothing else is there."""
        owner = taken.get(path.casefold())
        if owner is not None:
            return owner == conv_id
        return not (self.output / path).exists()

    def _write_one(
        self, conversation: Conversation, claimed: dict[str, str], assets: AssetStore
    ) -> None:
        """Write the note of one conversation, and the files that belong to it.

        The order protects what is already there:

        1. Find out whether the user edited or deleted the note. An edited one stays at its
           place, also when the layout or the title would give it another one. For a deleted
           one nothing more is done. For a note that is there without a record, this is only
           known after step 2, when its text can be compared.
        2. Save the pictures, make the text, and save the documents and drawings, all before
           the note, so that it doesn't link to something that isn't there yet.
        3. Write the note, unless it was edited or is right already.
        4. Only then say that its older files may go. If the note was kept, or an error
           stopped this, the note that is on the disk may still show them.

        With ``force``, an edited or deleted note is written like any other.

        Args:
            conversation: The chat.
            claimed: The path of each conversation's note, by id.
            assets: Copies the attachments.

        Raises:
            OSError: If the note or a file of it can't be written. The caller reports it and
                goes on with the next one. The next run tries again.
        """
        rel = claimed[conversation.id]
        target = self.output / rel
        previous = self.state.entries.get(conversation.id)
        adopted = conversation.id in self._adopted
        if previous is not None and previous.deleted and not self.force:
            self.report.deleted_skipped += 1
            return

        # A note the user edited stays where it is, so what belongs beside it goes there too.
        edited = previous is not None and not previous.deleted and self._edited(previous)
        if previous is not None and edited and not self.force:
            rel = previous.path
            target = self.output / rel

        # The counter is for the whole run, so the difference tells about this note.
        missing_before = self.diagnostics.counters["missing_web_pictures"]
        owner = f"conversation:{conversation.id}"
        pictures = self._write_pictures(conversation, rel, owner)
        if self.diagnostics.counters["missing_web_pictures"] > missing_before:
            self.report.without_pictures.append(rel)
        note = render_conversation(
            conversation,
            self.options,
            lambda a: assets.link_from(target, a),
            lambda path: Path(os.path.relpath(self.output / path, target.parent)).as_posix(),
            pictures,
        )
        for path, document in document_files(conversation).items():
            self._write_managed(path, (document.content.rstrip("\n") + "\n").encode(), owner)
        for path, drawing in drawing_files(conversation).items():
            if drawing.svg is not None:
                beside = (PurePosixPath(rel).parent / path).as_posix()
                self._write_managed(beside, (drawing.svg + "\n").encode(), owner)
        data = note.text.encode()
        digest = _sha(data)
        if previous is None or previous.deleted:
            # An adopted note has no history: any difference may be the user's.
            edited = adopted and _sha(target.read_bytes()) != digest
        canonical = note_path(conversation, self.layout, self.options, self.name_separator)
        entry = Entry(
            path=rel,
            sha256=digest,
            title=conversation.title,
            created=conversation.created.astimezone(UTC).isoformat(),
            updated=conversation.updated.astimezone(UTC).isoformat(),
            messages=note.messages,
            pinned=(previous is not None and previous.pinned) or (adopted and rel != canonical),
        )
        if edited and not self.force:
            # Its files from earlier runs stay as well: the note may still show them.
            if previous is not None and previous.sha256 == digest:
                self.report.edited_current += 1
            else:
                self.report.kept_edits.append(rel)
            if previous is None:
                self.state.entries[conversation.id] = entry  # adopt it, edits and all
            return

        # Record the note only once it is on disk: a failed write is retried next run
        # instead of looking like a note the user deleted.
        if previous is None or previous.deleted:
            if adopted and not edited:
                self.report.unchanged += 1
            else:
                _atomic_write(target, data)
                if adopted:
                    self.report.updated += 1
                else:
                    self.report.created += 1
        elif previous.path == rel and previous.sha256 == digest and target.exists() and not edited:
            self.report.unchanged += 1
        else:
            _atomic_write(target, data)
            if previous.path != rel:
                old = self.output / previous.path
                # A change of case only names the same file on macOS and Windows.
                if old.exists() and not old.samefile(target):
                    old.unlink()
                    _remove_empty_parents(old, self.output)
                self.report.moved += 1
            else:
                self.report.updated += 1
        self.state.entries[conversation.id] = entry
        # Only now does no note need the files that an earlier run made for it. Had the
        # note not been written, the old one would still be there, and show them.
        self._owners_done.add(owner)

    def _edited(self, entry: Entry) -> bool:
        """Tell whether the user changed a note since convoviz wrote it.

        Args:
            entry: What was recorded about the note.

        Returns:
            True if its content isn't what was written. A note that isn't there was not
            edited.

        Raises:
            OSError: If it is there and can't be read, for example because it is locked. It
                is not known then whether it was edited, so it must not be written.
        """
        path = self.output / entry.path
        try:
            return _sha(path.read_bytes()) != entry.sha256
        except FileNotFoundError:
            return False

    # ------------------------------------------------------------------ other files

    def _write_managed(self, rel: str, data: bytes, owner: str = "") -> None:
        """Write a generated file unless the user changed it or it isn't convoviz's.

        A file with the content that is wanted, or the content that was written last time,
        may be replaced. Any other one was changed or made by somebody else. It is left
        alone and named in the summary, unless ``force`` is set.

        A document can come back under a name that differs only in its case. On Windows and
        macOS that is the same file, so its record is moved to the new name. Without that,
        convoviz would take its own file for one of the user's.

        Args:
            rel: The path from the root of the archive.
            data: The content.
            owner: What the file was generated from, such as "project:<id>", or nothing for
                a page of the whole archive. It can be removed later only if it has an
                owner.

        Raises:
            OSError: If it can't be read or written.
        """
        path = self.output / rel
        digest = _sha(data)
        self._produced.add(rel)
        old = self._last_name(rel, owner)
        if owner:
            self.state.owners[rel] = owner
        else:
            self.state.owners.pop(rel, None)
        if path.exists():
            current = _sha(path.read_bytes())
            if current not in (digest, self.state.files.get(old)) and not self.force:
                self.report.kept_files.append(rel)
                return
            self._rename_case(old, rel)
            if current != digest:
                _atomic_write(path, data)
        else:
            _atomic_write(path, data)
        if old != rel:
            # The file has one name now. What was written under the other is gone.
            self.state.files.pop(old, None)
            self.state.owners.pop(old, None)
        self.state.files[rel] = digest
        self._recorded[rel.casefold()] = rel

    def _last_name(self, rel: str, owner: str) -> str:
        """Find the name under which convoviz last wrote a file.

        Args:
            rel: The path that the file has now.
            owner: What it is generated from. A file of another owner is never the same one.

        Returns:
            The old path if it differs from ``rel`` only in its case and both lead to one
            file, or neither leads to any. Otherwise ``rel``, also if that has a record of
            its own.
        """
        old = self._recorded.get(rel.casefold(), rel)
        if rel in self.state.files or self.state.owners.get(old, owner) != owner:
            return rel
        # Two names that differ only in case are one file on Windows and macOS, not on Linux.
        same = _file_identity(self.output / old) == _file_identity(self.output / rel)
        return old if same else rel

    def _rename_case(self, old: str, new: str) -> None:
        """Give a file its new spelling if only the case of its name differs.

        That way links work after a copy to Linux. If that fails, it keeps the old one.

        Args:
            old: The path it has.
            new: The path it should have. Nothing is done unless the names of the files,
                without their folders, differ in their case alone.
        """
        source, target = self.output / old, self.output / new
        if source.name != target.name and source.name.casefold() == target.name.casefold():
            with contextlib.suppress(OSError):  # under its old name it can be read here too
                source.rename(target)

    def _write_pictures(
        self, conversation: Conversation, note: str, owner: str
    ) -> dict[str, list[str]]:
        """Save a note's web pictures beside it.

        They are saved before the note is written, one by one. A picture that can't be saved
        costs only itself: there is a warning, and the note keeps its link.

        A picture may be impossible to get again, so one that is there is never replaced,
        also if the user edited it. Those that an earlier run put beside the note's old
        place are used too.

        Args:
            conversation: The chat.
            note: The path of its note from the root of the archive.
            owner: What the files are recorded for.

        Returns:
            The paths of the saved pictures from the note, by ``WebPicture.key``.
        """
        folder = PurePosixPath(note).parent
        earlier = self._picture_places.get(owner, [])
        # The note's own folder first, and each one only once.
        places = list(dict.fromkeys(self.output / p for p in [folder, *earlier]))
        written: dict[str, list[str]] = {}
        for key, path, source in self.pictures.files(conversation, places):
            rel = (folder / path).as_posix()
            try:
                rel = self._write_picture(rel, source)
            except OSError as exc:
                self.diagnostics.warn(f"could not save the web picture {rel}: {exc}")
                continue
            self._produced.add(rel)
            self.state.owners[rel] = owner
            # The name can have got a number, so the link is made from what was really
            # written.
            written.setdefault(key, []).append(PurePosixPath(rel).relative_to(folder).as_posix())
        return written

    def _write_picture(self, rel: str, data: bytes | Path) -> str:
        """Save a picture under its name, or under the next free one if another file has that.

        Only a file that is written here is recorded as convoviz's. One that is there
        already with the same content is used as it is, and stays the user's if it was.

        Args:
            rel: Where it should go, from the root of the archive.
            data: The picture, or the file that has it.

        Returns:
            Where it is now.

        Raises:
            OSError: If it can't be read or written.
        """
        path = PurePosixPath(rel)
        for number in itertools.count(1):
            name = path if number == 1 else path.with_stem(f"{path.stem} ({number})")
            target = self.output / name
            if not target.exists():
                _atomic_write(target, data)
                self.state.files[name.as_posix()] = _file_sha(target)
                break
            if isinstance(data, Path):
                if target.is_file() and _same_content(data, target):
                    break
            elif target.is_file() and _file_sha(target) == _sha(data):
                break
        return name.as_posix()

    def _write_account_pages(self, export: LoadedExport) -> list[tuple[str, str]]:
        """Write the pages about the account: custom instructions, projects and memory.

        Args:
            export: Everything that was read. Only Claude's export has projects and memory.

        Returns:
            The label and the path of each page, for the index.

        Raises:
            OSError: If one can't be written.
        """
        pages: list[tuple[str, str]] = []
        tz = self.options.timezone
        instructions = render_instructions(export.conversations, self._link_from_root, tz)
        if instructions is not None:
            self._write_managed(INSTRUCTIONS_PAGE, instructions.encode())
            pages.append(("Custom instructions", INSTRUCTIONS_PAGE))
        # A project that is no longer in the export may have had the name of one that is. Its
        # documents keep that name for it too, even if its note is gone.
        present = {f"project:{project.id}" for project in export.projects}
        taken = {
            # A document says by its folder which name is meant, and a note by its own name
            # without ".md". Only what is still on the disk keeps a name.
            name if inside else name.removesuffix(".md")
            for rel, owner in self.state.owners.items()
            if owner.startswith("project:") and owner not in present
            if rel.startswith(f"{PROJECTS_DIR}/") and (self.output / rel).exists()
            for name, inside, _ in [rel.removeprefix(f"{PROJECTS_DIR}/").partition("/")]
        }
        for path, project in project_paths(export.projects, taken).items():
            owner = f"project:{project.id}"
            docs = project_doc_paths(path, project)
            for doc, doc_path in zip(project.docs, docs, strict=True):
                self._write_managed(doc_path, (doc.content.rstrip("\n") + "\n").encode(), owner)
            page = render_project(project, docs, path, self.options).encode()
            self._write_managed(path, page, owner)
            self._owners_done.add(owner)
            pages.append((f"Project: {project.name}", path))
        if export.memory is not None:
            self._write_managed(MEMORY_PAGE, render_memory(export.memory, tz).encode())
            pages.append((MEMORY_PAGE.removesuffix(".md"), MEMORY_PAGE))
        return pages

    def _remove_outdated(self) -> None:
        """Remove files generated for a conversation or project that no longer produces them.

        Only owners handled in this run are considered, so a conversation missing from a
        partial export keeps its files. A file the user changed is kept (and forgotten);
        folders left empty are removed. A web picture is removed only when the same one was
        saved elsewhere: it may be the only copy, so an unneeded one stays.

        A new name that differs only in its case is the same file on Windows and macOS, as
        is one in a folder that a link leads to. Such a file stays, under its new name.

        This runs after the notes and the pages about the account were written, because only
        then it is known what is still needed of theirs.
        """
        files: dict[tuple[int, int], str] = {}
        # Asking the file system about every file is slow, so it is done only if something
        # is about to go.
        if any(
            o in self._owners_done and r not in self._produced for r, o in self.state.owners.items()
        ):
            for rel in self._produced:
                if (identity := _file_identity(self.output / rel)) is not None:
                    files[identity] = rel
        # The pictures that this run saved or used, by whose they are and which picture it
        # is. The title isn't looked at, since it is what may have changed.
        copies: dict[tuple[str, str | None], list[str]] = defaultdict(list)
        for rel in self._produced:
            if (path := PurePosixPath(rel)).parent.name == PICTURES_DIR:
                copies[self.state.owners.get(rel, ""), picture_identity(path)].append(rel)
        for rel, owner in list(self.state.owners.items()):
            if owner not in self._owners_done or rel in self._produced:
                continue
            path = self.output / rel
            # The numbers 0 and 0 stand for a path that leads nowhere, so that it finds
            # nothing.
            if (new := files.get(_file_identity(path) or (0, 0))) is not None:
                recorded = self.state.files.pop(rel, None)
                if recorded is not None:
                    self.state.files.setdefault(new, recorded)
                self._rename_case(rel, new)
                del self.state.owners[rel]
                continue
            if path.parent.name == PICTURES_DIR and path.exists():
                same = copies[owner, picture_identity(path)]
                if not any(_same_content(path, self.output / other) for other in same):
                    continue
            recorded = self.state.files.pop(rel, None)
            del self.state.owners[rel]
            try:
                # Not the file that was written: the user changed it, or put another one
                # there.
                if not path.is_file() or _file_sha(path) != recorded:
                    continue
                path.unlink()
            except OSError as exc:
                self.diagnostics.warn(f"could not remove the outdated {rel}: {exc}")
                continue
            self.report.removed_files += 1
            _remove_empty_parents(path, self.output)

    def _link_from_root(self, conversation: Conversation) -> str | None:
        entry = self.state.entries.get(conversation.id)
        if entry is None or entry.deleted:
            return None
        return quote(entry.path, safe="/._-~")

    def _index(self, pages: list[tuple[str, str]]) -> bytes:
        entries = sorted(
            (e for e in self.state.entries.values() if not e.deleted),
            key=lambda e: e.created,
            reverse=True,
        )
        lines = [
            "# Conversations",
            "",
            (
                f"{len(entries):,} conversation{'' if len(entries) == 1 else 's'}. "
                "Open `Conversations.base` in Obsidian "
                "for a sortable table, or `insights.html` for charts."
            ),
        ]
        if pages:
            links = (
                f"[{escape_inline(label)}]({quote(path, safe='/._-~')})" for label, path in pages
            )
            lines += ["", f"Also here: {', '.join(links)}."]
        year_month = ""
        for entry in entries:
            when = _parse_iso(entry.created)
            group = f"{local_time(when, self.options.timezone):%Y · %B}" if when else "Undated"
            if group != year_month:
                lines += ["", f"## {group}", ""]
                year_month = group
            link = quote(entry.path, safe="/._-~")
            day = f"{local_time(when, self.options.timezone):%d}" if when else ""
            prefix = f"{day} · " if day else ""
            lines.append(f"- {prefix}[{escape_inline(entry.title)}]({link})")
        return ("\n".join(lines) + "\n").encode()


# Notes are matched by property, not folder, so ones the user moves stay in the table.
_BASE = """\
filters:
  and:
    - file.ext == "md"
    - or:
        - note.source == "chatgpt"
        - note.source == "claude"
properties:
  file.name:
    displayName: Conversation
  note.source:
    displayName: Assistant
  note.created:
    displayName: Created
  note.updated:
    displayName: Updated
  note.messages:
    displayName: Messages
  note.models:
    displayName: Models
views:
  - type: table
    name: All conversations
    order:
      - file.name
      - created
      - updated
      - messages
      - models
      - source
    sort:
      - property: created
        direction: DESC
  - type: table
    name: Starred
    filters:
      and:
        - starred == true
    order:
      - file.name
      - created
      - messages
    sort:
      - property: created
        direction: DESC
"""

_ID_LINE_RE = re.compile(
    r"""^conversation_id:[ \t]*["']?([^"'\r\n]+?)["']?[ \t]*\r?$""", re.MULTILINE
)


def _find_notes(output: Path) -> dict[str, list[str]]:
    """Every Markdown note under ``output`` that carries a ``conversation_id`` property.

    Hidden folders (``.convoviz``, ``.obsidian``, Obsidian's ``.trash``),
    ``attachments``, ``canvas``, ``artifacts`` and ``projects`` are skipped. Only
    the first few KB of each file are read.
    """
    found: dict[str, list[str]] = defaultdict(list)
    for folder, subfolders, names in os.walk(output):
        subfolders[:] = sorted(
            d
            for d in subfolders
            if not d.startswith(".")
            and d not in ("attachments", CANVAS_DIR, ARTIFACTS_DIR, PROJECTS_DIR)
        )
        for name in sorted(names):
            if not name.endswith(".md"):
                continue
            path = Path(folder) / name
            try:
                with path.open("rb") as handle:
                    head = handle.read(8192)
            except OSError:
                continue
            if not head.startswith(b"---"):
                continue
            end = head.find(b"\n---", 3)
            properties = head[: end if end != -1 else len(head)].decode("utf-8", "replace")
            match = _ID_LINE_RE.search(properties)
            if match:
                found[match.group(1)].append(path.relative_to(output).as_posix())
    return found


def _parse_iso(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _remove_empty_parents(path: Path, root: Path) -> None:
    parent = path.parent
    while parent != root and root in parent.parents:
        try:
            parent.rmdir()
        except OSError:
            return
        parent = parent.parent
