from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from factory import BASE_TIME, PNG_1PX, ClaudeBuilder, ConversationBuilder, tool_use, write_export

from convoviz import writer as writer_module
from convoviz.assets import sniff_extension
from convoviz.chatgpt.files import AssetIndex
from convoviz.claude import parse_conversation as parse_claude
from convoviz.diagnostics import Diagnostics
from convoviz.load import LoadedExport
from convoviz.model import Project, ProjectDoc
from convoviz.render import RenderOptions, project_paths
from convoviz.writer import Writer, WriteReport

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from convoviz.writer import Layout


def _conv(
    title: str = "Chat", n: int = 1, text: str = "answer", created: float | None = None
) -> dict:
    b = ConversationBuilder(
        title=title,
        conversation_id=f"00000000-0000-4000-8000-{n:012d}",
        create_time=created or BASE_TIME,
    )
    b.user("question")
    b.add(
        "tool",
        {
            "content_type": "multimodal_text",
            "parts": [
                {
                    "content_type": "image_asset_pointer",
                    "asset_pointer": "sediment://file_00000000img1",
                }
            ],
        },
    )
    b.assistant(text)
    return b.build()


@pytest.fixture
def run(tmp_path: Path, load, options: RenderOptions):
    out = tmp_path / "out"

    def _run(
        conversations: list[dict],
        *,
        force: bool = False,
        layout: Layout = "year",
        name_separator: str = " ",
        files: dict | None = None,
        progress=None,
    ):
        path = write_export(
            tmp_path / "export.zip",
            conversations,
            files=files if files is not None else {"file_00000000img1-x.dat": PNG_1PX},
        )
        export, _ = load(path)
        diagnostics = Diagnostics()
        writer = Writer(
            out, options, diagnostics, layout=layout, name_separator=name_separator, force=force
        )
        report = writer.write(export, progress=progress)
        return report, out

    return _run


def _notes(out: Path) -> list[str]:
    return sorted(p.relative_to(out).as_posix() for p in (out / "conversations").rglob("*.md"))


def test_first_run_layout(run) -> None:
    report, out = run([_conv()])
    assert report.created == 1
    assert _notes(out) == ["conversations/2026/2026-01-01 Chat.md"]
    assert (out / "index.md").exists()
    assert (out / "Conversations.base").exists()
    assert [p.name for p in (out / "attachments").iterdir()] == ["image_0000img1.png"]
    note = (out / "conversations/2026/2026-01-01 Chat.md").read_text()
    assert "![](../../attachments/image_0000img1.png)" in note
    state = json.loads((out / ".convoviz/state.json").read_text())
    assert state["version"] == 2
    assert list(state["conversations"]) == ["00000000-0000-4000-8000-000000000001"]


def test_flat_layout(run) -> None:
    _, out = run([_conv()], layout="flat")
    assert _notes(out) == ["conversations/2026-01-01 Chat.md"]


def test_month_layout(run) -> None:
    march = BASE_TIME + 72 * 86_400  # 2026-03-14
    _, out = run([_conv(), _conv("Later", 2, created=march)], layout="month")
    assert _notes(out) == [
        "conversations/2026/01/2026-01-01 Chat.md",
        "conversations/2026/03/2026-03-14 Later.md",
    ]
    note = (out / "conversations/2026/01/2026-01-01 Chat.md").read_text()
    assert "![](../../../attachments/image_0000img1.png)" in note


def test_switching_to_month_layout_moves_only_untouched_notes(run) -> None:
    # An archive written by year, then converted again by month: notes convoviz
    # manages move into month folders; a note the user edited stays where it is.
    _, out = run([_conv("Kept", 1), _conv("Edited", 2)])
    edited = out / "conversations/2026/2026-01-01 Edited.md"
    edited.write_text(edited.read_text() + "\nMy notes\n")
    report, _ = run([_conv("Kept", 1), _conv("Edited", 2)], layout="month")
    assert report.moved == 1
    assert _notes(out) == [
        "conversations/2026/01/2026-01-01 Kept.md",
        "conversations/2026/2026-01-01 Edited.md",
    ]
    assert "My notes" in edited.read_text()


def test_month_migration_keeps_a_pinned_note_on_the_suffixed_name(run) -> None:
    # The factory's IDs share their first eight characters, so both "Same" notes
    # want the suffix "(00000000)", the name the user gave the pinned note.
    conversations = [_conv("Same", 1), _conv("Same", 2), _conv("Pinned", 3)]
    _, out = run(conversations)
    pinned = out / "conversations/2026/01/2026-01-01 Same (00000000).md"
    pinned.parent.mkdir()
    (out / "conversations/2026/2026-01-01 Pinned.md").rename(pinned)
    edited = pinned.read_bytes() + b"\nKeep my edits\n"
    pinned.write_bytes(edited)

    run(conversations, layout="month")
    report, _ = run(conversations, layout="month")

    assert pinned.read_bytes() == edited
    assert _notes(out) == [
        "conversations/2026/01/2026-01-01 Same (00000000) (2).md",
        "conversations/2026/01/2026-01-01 Same (00000000).md",
        "conversations/2026/01/2026-01-01 Same.md",
    ]
    entries = json.loads((out / ".convoviz/state.json").read_text())["conversations"]
    assert len({entry["path"] for entry in entries.values()}) == 3
    assert entries["00000000-0000-4000-8000-000000000003"]["pinned"]
    assert (out / "index.md").read_text().count("Same%20%2800000000%29.md)") == 1
    assert report.moved == 0


def test_name_separator_sets_off_the_date_even_from_a_dated_title(run) -> None:
    # A title the user already started with a date keeps it: the name shows the
    # real title, and the separator marks where convoviz's date ends.
    _, out = run([_conv(), _conv("2026-01-01 - 8am - Plan", 2)], name_separator=" -- ")
    assert _notes(out) == [
        "conversations/2026/2026-01-01 -- 2026-01-01 - 8am - Plan.md",
        "conversations/2026/2026-01-01 -- Chat.md",
    ]


def test_changing_the_name_separator_renames_only_untouched_notes(run) -> None:
    _, out = run([_conv("Kept", 1), _conv("Edited", 2)])
    edited = out / "conversations/2026/2026-01-01 Edited.md"
    edited.write_text(edited.read_text() + "\nMy notes\n")
    report, _ = run([_conv("Kept", 1), _conv("Edited", 2)], name_separator=" -- ")
    assert report.moved == 1
    assert _notes(out) == [
        "conversations/2026/2026-01-01 -- Kept.md",
        "conversations/2026/2026-01-01 Edited.md",
    ]
    assert "My notes" in edited.read_text()


def test_separators_that_look_the_same_give_the_same_name(run) -> None:
    # "e" plus a combining acute accent, then the precomposed "é": the name is
    # normalized, so the second run finds the note already where it belongs.
    decomposed, precomposed = " e\u0301 ", " \u00e9 "
    _, out = run([_conv()], name_separator=decomposed)

    report, _ = run([_conv()], name_separator=precomposed)

    assert _notes(out) == ["conversations/2026/2026-01-01 \u00e9 Chat.md"]
    assert (report.created, report.moved) == (0, 0)


def test_non_latin_titles_keep_their_filenames(run) -> None:
    # Issue #64: 0.x reduced titles to ASCII, so Cyrillic ones became "untitled".
    _, out = run([_conv("Синонимы для каталога")])
    assert _notes(out) == ["conversations/2026/2026-01-01 Синонимы для каталога.md"]
    note = (out / _notes(out)[0]).read_text(encoding="utf-8")
    assert 'title: "Синонимы для каталога"' in note


def test_rerun_is_incremental(run) -> None:
    run([_conv()])
    report, _ = run([_conv()])
    assert (report.created, report.updated, report.unchanged) == (0, 0, 1)
    report, out = run([_conv(text="better answer")])
    assert report.updated == 1
    assert "better answer" in (out / _notes(out)[0]).read_text()


def test_title_change_moves_the_note(run) -> None:
    run([_conv("Old name")])
    report, out = run([_conv("New name")])
    assert report.moved == 1
    assert _notes(out) == ["conversations/2026/2026-01-01 New name.md"]


def test_title_change_in_case_only_keeps_the_note(run) -> None:
    # On macOS and Windows both names are the same file: it must not be deleted.
    run([_conv("chat about rust")])
    report, out = run([_conv("Chat about Rust")])
    assert report.moved == 1
    assert [n.casefold() for n in _notes(out)] == [
        "conversations/2026/2026-01-01 chat about rust.md"
    ]
    assert 'title: "Chat about Rust"' in (out / _notes(out)[0]).read_text()


def test_failed_write_is_retried_on_the_next_run(run, monkeypatch) -> None:
    from convoviz import writer

    real = writer._atomic_write

    def fail_on_notes(path, data) -> None:
        if path.suffix == ".md" and "conversations" in path.parts:
            raise OSError(28, "No space left on device")
        real(path, data)

    monkeypatch.setattr(writer, "_atomic_write", fail_on_notes)
    report, out = run([_conv()])
    assert report.created == 0
    assert _notes(out) == []
    monkeypatch.setattr(writer, "_atomic_write", real)
    report, _ = run([_conv()])
    assert (report.created, report.deleted_skipped) == (1, 0)
    assert len(_notes(out)) == 1


def test_user_edits_are_kept_unless_forced(run) -> None:
    _, out = run([_conv()])
    note = out / _notes(out)[0]
    note.write_text(note.read_text() + "\nMy notes\n")
    report, _ = run([_conv()])
    assert (report.kept_edits, report.edited_current) == ([], 1)  # nothing newer to lose
    report, _ = run([_conv(text="changed")])
    assert report.kept_edits == ["conversations/2026/2026-01-01 Chat.md"]
    assert "My notes" in note.read_text()
    report, _ = run([_conv("Renamed", text="changed")])
    assert report.kept_edits
    assert "My notes" in note.read_text()  # not moved either
    report, _ = run([_conv(text="changed")], force=True)
    assert report.updated == 1
    assert "My notes" not in note.read_text()


def test_conversations_absent_from_new_export_are_kept(run) -> None:
    run([_conv("First", 1), _conv("Second", 2)])
    report, out = run([_conv("Second", 2)])
    assert report.total_notes == 2
    assert len(_notes(out)) == 2
    assert "First" in (out / "index.md").read_text()


def test_same_title_same_day_gets_distinct_names(run) -> None:
    _, out = run([_conv("Same", 1), _conv("Same", 2)])
    assert _notes(out) == [
        "conversations/2026/2026-01-01 Same (00000000).md",
        "conversations/2026/2026-01-01 Same.md",
    ]


def test_unrelated_user_file_is_not_overwritten(run, tmp_path: Path) -> None:
    target = tmp_path / "out/conversations/2026/2026-01-01 Chat.md"
    target.parent.mkdir(parents=True)
    target.write_text("mine")
    _, out = run([_conv()])
    assert target.read_text() == "mine"
    assert len(_notes(out)) == 2


def test_unrelated_user_file_on_the_suffixed_name_is_not_overwritten(run, tmp_path: Path) -> None:
    # The second "Same" note would take the ID-suffixed name, but the user has a
    # file there, so it takes the next free numbered name instead.
    target = tmp_path / "out/conversations/2026/2026-01-01 Same (00000000).md"
    target.parent.mkdir(parents=True)
    target.write_text("mine")

    _, out = run([_conv("Same", 1), _conv("Same", 2)])

    assert target.read_text() == "mine"
    assert _notes(out) == [
        "conversations/2026/2026-01-01 Same (00000000) (2).md",
        "conversations/2026/2026-01-01 Same (00000000).md",
        "conversations/2026/2026-01-01 Same.md",
    ]


def test_corrupt_state_is_ignored(run, tmp_path: Path) -> None:
    state = tmp_path / "out/.convoviz/state.json"
    state.parent.mkdir(parents=True)
    state.write_text("{not json")
    report, _ = run([_conv()])
    assert report.created == 1


def test_missing_attachments_are_counted(run) -> None:
    report, out = run([_conv()], files={})
    assert report.attachments_missing == 1
    assert "not included in the export" in (out / _notes(out)[0]).read_text()


def test_empty_export(tmp_path: Path, options: RenderOptions) -> None:
    from convoviz.chatgpt.files import AssetIndex

    report = Writer(tmp_path / "o", options, Diagnostics()).write(LoadedExport([], AssetIndex()))
    assert report.total_notes == 0
    assert (tmp_path / "o/index.md").exists()


@pytest.mark.parametrize(
    ("head", "ext"),
    [
        (PNG_1PX, ".png"),
        (b"\xff\xd8\xff\xe0", ".jpg"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", ".webp"),
        (b"RIFF\x00\x00\x00\x00WAVEfmt ", ".wav"),
        (b"%PDF-1.7", ".pdf"),
        (b"\x00\x00\x00\x18ftypmp42", ".mp4"),
        (b"\x00\x00\x00\x1cftypavif", ".avif"),
        (b"\x00\x00\x00\x14ftypqt  ", ".mov"),
        (b"plain text", ".txt"),
        (b"\x00\x01\x02\xff", None),
    ],
)
def test_sniff_extension(head: bytes, ext: str | None) -> None:
    assert sniff_extension(head) == ext


def test_dates_follow_the_configured_timezone(tmp_path: Path, load, options: RenderOptions) -> None:
    from zoneinfo import ZoneInfo

    evening_utc = 1_767_297_600.0  # 2026-01-01T20:00:00Z = 2026-01-02 05:00 in Tokyo
    export, _ = load(write_export(tmp_path / "e.zip", [_conv(created=evening_utc)]))
    tokyo = replace(options, timezone=ZoneInfo("Asia/Tokyo"))
    Writer(tmp_path / "out", tokyo, Diagnostics()).write(export)
    assert _notes(tmp_path / "out") == ["conversations/2026/2026-01-02 Chat.md"]


def test_month_folder_follows_the_configured_timezone(
    tmp_path: Path, load, options: RenderOptions
) -> None:
    from zoneinfo import ZoneInfo

    month_end_utc = 1_769_889_600.0  # 2026-01-31T20:00:00Z = 2026-02-01 05:00 in Tokyo
    export, _ = load(write_export(tmp_path / "e.zip", [_conv(created=month_end_utc)]))
    tokyo = replace(options, timezone=ZoneInfo("Asia/Tokyo"))
    Writer(tmp_path / "out", tokyo, Diagnostics(), layout="month").write(export)
    assert _notes(tmp_path / "out") == ["conversations/2026/02/2026-02-01 Chat.md"]


def test_interrupted_run_is_resumed_without_duplicates(run) -> None:
    conversations = [_conv(f"Chat {n}", n) for n in range(1, 5)]

    def interrupt_after_two(conversation) -> None:
        if conversation.title == "Chat 2":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(conversations, progress=interrupt_after_two)
    report, out = run(conversations)
    assert (report.created, report.unchanged) == (2, 2)
    assert len(_notes(out)) == 4


def test_lost_state_adopts_notes_instead_of_duplicating(run, tmp_path: Path) -> None:
    _, out = run([_conv("A", 1), _conv("B", 2)])
    edited = out / "conversations/2026/2026-01-01 B.md"
    edited.write_text(edited.read_text() + "\nmine\n")
    (out / ".convoviz/state.json").unlink()
    report, _ = run([_conv("A", 1), _conv("B", 2)])
    assert len(_notes(out)) == 2
    assert report.unchanged == 1
    assert report.kept_edits == ["conversations/2026/2026-01-01 B.md"]
    assert "mine" in edited.read_text()


def test_moved_note_is_updated_where_it_is(run) -> None:
    _, out = run([_conv()])
    moved = out / "Projects/Trip/My chat.md"
    moved.parent.mkdir(parents=True)
    (out / _notes(out)[0]).rename(moved)
    report, _ = run([_conv("Renamed in ChatGPT", text="better answer")])
    assert report.updated == 1
    assert _notes(out) == []
    assert "better answer" in moved.read_text()
    assert "Projects/Trip/My%20chat.md" in (out / "index.md").read_text()
    report, _ = run([_conv("Renamed in ChatGPT", text="better answer")])
    assert report.unchanged == 1


def test_deleted_note_stays_deleted_unless_forced(run) -> None:
    _, out = run([_conv("Keep", 1), _conv("Drop", 2)])
    (out / "conversations/2026/2026-01-01 Drop.md").unlink()
    report, _ = run([_conv("Keep", 1), _conv("Drop", 2)])
    assert report.deleted_skipped == 1
    assert _notes(out) == ["conversations/2026/2026-01-01 Keep.md"]
    assert "Drop" not in (out / "index.md").read_text()
    assert report.total_notes == 1
    report, _ = run([_conv("Keep", 1), _conv("Drop", 2)], force=True)
    assert report.created == 1
    assert len(_notes(out)) == 2


def test_note_in_obsidian_trash_counts_as_deleted(run) -> None:
    _, out = run([_conv()])
    trash = out / ".trash"
    trash.mkdir()
    (out / _notes(out)[0]).rename(trash / "Chat.md")
    report, _ = run([_conv()])
    assert report.deleted_skipped == 1


def test_generated_files_the_user_changed_are_kept(run, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "index.md").write_text("# My vault home\n")
    report, _ = run([_conv()])
    assert report.kept_files == ["index.md"]
    assert (out / "index.md").read_text() == "# My vault home\n"
    base = out / "Conversations.base"
    base.write_text(base.read_text() + "  - type: cards\n    name: Mine\n")
    report, _ = run([_conv("Other title")])
    assert report.kept_files == ["index.md", "Conversations.base"]
    assert "Mine" in base.read_text()
    (out / "index.md").unlink()
    report, _ = run([_conv()])
    assert report.kept_files == ["Conversations.base"]
    assert "Chat" in (out / "index.md").read_text()


def _with_instructions(title: str, n: int, created: float, profile: str) -> dict:
    b = ConversationBuilder(
        title=title, conversation_id=f"00000000-0000-4000-8000-{n:012d}", create_time=created
    )
    b.add(
        "user",
        {
            "content_type": "user_editable_context",
            "user_profile": profile,
            "user_instructions": "Be <brief>.\n# Always",
        },
    )
    b.user("question")
    b.assistant("answer")
    return b.build()


def test_custom_instructions_page(run) -> None:
    day = 86400
    _, out = run(
        [
            _with_instructions("Old", 1, BASE_TIME, "I cook."),
            _with_instructions("Newer", 2, BASE_TIME + 5 * day, "I cook and code."),
            _with_instructions("Newest", 3, BASE_TIME + 9 * day, "I cook and code."),
            _conv(n=4),
        ]
    )
    page = (out / "Custom instructions.md").read_text(encoding="utf-8")
    newest = page.index("## 2026-01-06 to 2026-01-10 · 2 conversations")
    oldest = page.index("## 2026-01-01 · 1 conversation\n")
    assert newest < oldest
    assert "I cook and code." in page
    assert "Be &lt;brief>.\n### Always" in page  # typed text is shown literally
    assert "Last used in [Newest](conversations/2026/2026-01-10%20Newest.md)." in page


def test_no_custom_instructions_page_without_instructions(run) -> None:
    _, out = run([_conv()])
    assert not (out / "Custom instructions.md").exists()


def test_canvas_documents_are_saved_as_files(run) -> None:
    b = ConversationBuilder(title="Script", conversation_id="1a2b3c4d-0000-4000-8000-000000000009")
    b.user("write a script")
    b.add(
        "assistant",
        {
            "content_type": "code",
            "text": json.dumps({"name": "Tool: v1", "type": "code/python", "content": "x = 1"}),
        },
        recipient="canmore.create_textdoc",
    )
    b.user("rename x")
    update = {"updates": [{"pattern": "x", "replacement": "y", "multiple": True}]}
    b.add(
        "assistant",
        {"content_type": "code", "text": json.dumps(update)},
        recipient="canmore.update_textdoc",
    )
    _, out = run([b.build()])
    saved = out / "canvas" / "Tool v1 (1a2b3c4d).py"
    assert saved.read_text() == "y = 1\n"
    note = (out / _notes(out)[0]).read_text()
    assert note.count("Final version saved as") == 1
    assert "[Tool v1 (1a2b3c4d).py](../../canvas/Tool%20v1%20%281a2b3c4d%29.py)" in note

    saved.write_text("y = 2  # mine\n")
    report, _ = run([b.build()])
    assert saved.read_text() == "y = 2  # mine\n"  # the user's edit is kept
    assert report.kept_files == ["canvas/Tool v1 (1a2b3c4d).py"]


def _write_claude(
    out: Path, conversations: list[dict], projects: Sequence[Project] = ()
) -> WriteReport:
    parsed = [c for raw in conversations if (c := parse_claude(raw, Diagnostics()))]
    export = LoadedExport(parsed, AssetIndex(), list(projects))
    return Writer(out, RenderOptions(), Diagnostics()).write(export)


def _artifact_chat(title: str) -> dict:
    b = ClaudeBuilder(name="Poems")
    b.human("poem")
    data = {"command": "create", "id": "p", "type": "text/markdown", "title": title, "content": "x"}
    b.assistant([tool_use("artifacts", data)])
    return b.build()


def test_outdated_generated_files_are_removed(tmp_path: Path) -> None:
    out = tmp_path / "out"
    project = Project("b0b0b0b0-1", "Garden", docs=(ProjectDoc("soil.txt", "loam"),))
    _write_claude(out, [_artifact_chat("Old title")], [project])
    old = out / "artifacts/Old title (c1a0de00).md"
    assert old.exists()
    assert (out / "projects/Garden/soil.txt").exists()

    renamed = replace(project, name="Vegetables")
    report = _write_claude(out, [_artifact_chat("New title")], [renamed])
    assert not old.exists()
    assert (out / "artifacts/New title (c1a0de00).md").exists()
    assert not (out / "projects/Garden.md").exists()
    assert not (out / "projects/Garden").exists()  # the emptied folder too
    assert (out / "projects/Vegetables/soil.txt").read_text() == "loam\n"
    assert report.removed_files == 3


def test_outdated_files_are_kept_when_edited_or_not_in_this_export(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _write_claude(out, [_artifact_chat("Old title")])
    old = out / "artifacts/Old title (c1a0de00).md"
    report = _write_claude(out, [])  # a partial export: the conversation is missing
    assert old.exists()
    assert report.removed_files == 0
    old.write_text("mine\n")
    report = _write_claude(out, [_artifact_chat("New title")])
    assert old.read_text() == "mine\n"
    assert report.removed_files == 0


# A drawing with a place for its width, so that two versions of it are two files.
_DRAWING = '<svg viewBox="0 0 9 9"><rect width="{}" height="9"/></svg>'


def _drawn(width: int | None) -> dict:
    """Make a chat with a drawing, which can change from one export to the next.

    Args:
        width: The width of what is drawn. None leaves the drawing out.

    Returns:
        The raw conversation. Its id and title are always the same.
    """
    b = ConversationBuilder(title="Drawn", conversation_id="1a2b3c4d-0000-4000-8000-000000000001")
    b.user("draw")
    drawing = "" if width is None else _DRAWING.format(width)
    b.assistant(f"Here:\n\n{drawing}\n\nDone.")
    return b.build()


def _drawings(out: Path) -> list[Path]:
    """Find every saved drawing in the archive.

    Args:
        out: The root of the archive.

    Returns:
        Their paths in a fixed order, so that two lists can be compared.
    """
    return sorted(out.rglob("drawings/*.svg"))


def test_an_edited_note_keeps_its_drawings(run) -> None:
    """A note that the user edited stays, and still shows its first drawings.

    The files were once given up before it was known that the note would be kept. They were
    deleted at the end of the run, and the note had a broken picture.
    """
    # Arrange: a note with one drawing, which the user then changed.
    _, out = run([_drawn(1)])
    (note,) = (out / "conversations").rglob("*.md")
    (drawing,) = _drawings(out)
    note.write_text(note.read_text(encoding="utf-8") + "mine\n", encoding="utf-8")

    # Act and Assert: in another layout the note would be elsewhere, but it stays, and so
    # must its drawing.
    run([_drawn(1)], layout="month")
    assert note.exists()
    assert _drawings(out) == [drawing]

    # Act and Assert: the reply now has another drawing, and the note still shows the first
    # one. No drawing is saved where the note would have been.
    run([_drawn(2)], layout="month")
    assert drawing in _drawings(out)
    assert {path.parent for path in _drawings(out)} == {drawing.parent}


# Arrange: a later export in which the reply has another drawing, and one in which it has
# none.
@pytest.mark.parametrize("later", [2, None], ids=["changed", "removed"])
def test_an_edited_note_keeps_a_drawing_that_a_later_export_lacks(run, later: int | None) -> None:
    """What a newer export lacks can still be on show in an edited note.

    This also checks the other direction: once the note is replaced, the old drawing goes.
    Otherwise keeping every file forever would pass the test.
    """
    # Arrange: a note with one drawing, which the user then changed.
    _, out = run([_drawn(1)])
    (note,) = (out / "conversations").rglob("*.md")
    (drawing,) = _drawings(out)
    source = drawing.read_bytes()
    edited = note.read_text(encoding="utf-8") + "mine\n"
    note.write_text(edited, encoding="utf-8")

    # Act: run again with the later export.
    report, _ = run([_drawn(later)])
    # Assert: the note was reported as kept, and neither it nor its drawing changed.
    assert report.kept_edits == [note.relative_to(out).as_posix()]
    assert note.read_text(encoding="utf-8") == edited
    assert drawing.read_bytes() == source  # the edited note still shows it

    # Act and Assert: with ``force`` the note is replaced, and nothing shows the old drawing
    # any more.
    run([_drawn(later)], force=True)
    assert not drawing.exists()


def test_a_note_that_cannot_be_written_keeps_its_drawings(run, monkeypatch) -> None:
    """If the new note can't be written, the old one is still what the user has.

    Another program can have it locked. The old drawings were given up before that was
    known, so the old note lost them although nothing had replaced it.
    """
    # Arrange: a note with one drawing.
    _, out = run([_drawn(1)])
    (note,) = (out / "conversations").rglob("*.md")
    (drawing,) = _drawings(out)
    # Arrange: only the note is locked. The new drawing can be written, so the run gets as
    # far as it can before it fails.
    write = writer_module._atomic_write

    def locked(path: Path, data: bytes) -> None:
        """Refuse to write a note, as Windows does while another program has it open.

        Args:
            path: Where it should go.
            data: Its content.

        Raises:
            PermissionError: For every note.
        """
        if path.suffix == ".md" and "conversations" in path.parts:
            raise PermissionError("locked")
        write(path, data)

    # Act: the new layout would move the note and its drawing.
    monkeypatch.setattr(writer_module, "_atomic_write", locked)
    run([_drawn(1)], layout="month")
    # Assert: both are still where they were.
    assert note.exists()
    assert drawing.exists()

    # Act: run again without the lock.
    monkeypatch.undo()
    run([_drawn(1)], layout="month")
    # Assert: this time both were moved. So the first attempt wasn't recorded as done, and
    # no copy stays behind.
    assert not note.exists()
    assert not drawing.exists()
    assert len(_drawings(out)) == 1


def test_a_document_renamed_only_in_case_is_kept_and_updated(run) -> None:
    """A document whose name changes only in its case is still the same document.

    On Windows and macOS the new name leads to the old file. That was taken for a leftover
    and deleted, so the note linked to nothing.
    """

    def canvas(name: str, code: str) -> dict:
        """Make a chat with one Canvas document.

        Args:
            name: The name of the document.
            code: Its content.

        Returns:
            The raw conversation, always with the same id.
        """
        builder = ConversationBuilder(conversation_id="1a2b3c4d-0000-4000-8000-000000000001")
        builder.user("write a tool")
        document = json.dumps({"name": name, "type": "code/python", "content": code})
        content = {"content_type": "code", "text": document}
        builder.add("assistant", content, recipient="canmore.create_textdoc")
        return builder.build()

    # Arrange: the document under its first name.
    run([canvas("Tool", "a = 1")])
    # Act: the new name first with the same content and then with another one. These take
    # two ways in the code: a file that is right already, and one to be written.
    for code in ("a = 1", "a = 2"):
        report, out = run([canvas("tool", code)])
        # Assert: one file, with the new name and the right content. It wasn't mistaken for
        # a file of the user, which would have been left alone and reported.
        (saved,) = (out / "canvas").iterdir()
        assert saved.name.startswith("tool")
        assert saved.read_text(encoding="utf-8") == f"{code}\n"
        assert report.kept_files == []


def test_a_file_of_another_owner_is_not_taken_over(tmp_path: Path) -> None:
    """The archive can have the only copy of a deleted project's documents.

    A new project with the same name was once given the same folder, and its documents were
    written over the old ones. The two aren't in the same export, so no clash was seen.
    """

    def project(number: int, name: str, text: str) -> Project:
        """Make a project with one document.

        Args:
            number: A digit, from which the id is made.
            name: The name of the project.
            text: What is in the document. Its name is always the same.

        Returns:
            The project.
        """
        return Project(f"{number}" * 8, name, docs=(ProjectDoc("spec.txt", text),))

    # Arrange: the first project is in the archive.
    out = tmp_path / "out"
    _write_claude(out, [], [project(1, "Work", "the only copy")])
    # Act: exports with only the second one, whose name differs in its case and then not at
    # all. "work" is the same folder as "Work" on Windows, and another one on Linux.
    for name in ("work", "Work"):
        _write_claude(out, [], [project(2, name, "another")])
        # Assert: the text of the first is still in some file. Where the second one went is
        # left open.
        texts = {p.read_text(encoding="utf-8").strip() for p in out.rglob("spec*.txt")}
        assert "the only copy" in texts


# Arrange: a plain name, one that ends like a note, and one with a dot, from which a
# careless cut would take the end.
@pytest.mark.parametrize("name", ["Work", "Work.md", "v1.2"])
def test_the_documents_of_an_archived_project_are_kept_without_its_note(
    tmp_path: Path, name: str
) -> None:
    """A folder with documents keeps the name, even if its note is gone.

    The user may have deleted only the note. The name then looked free, and the documents
    were overwritten.
    """

    def project(identity: str, text: str) -> Project:
        """Make a project with one document.

        Args:
            identity: The id of the project.
            text: What is in the document.

        Returns:
            The project, with the name of this case.
        """
        return Project(identity, name, docs=(ProjectDoc("spec.txt", text),))

    # Arrange: a project in the archive, of which only the folder is left.
    out = tmp_path / "out"
    _write_claude(out, [], [project("1" * 8, "the only copy")])
    (out / f"projects/{name}.md").unlink()
    # Act: another project with the same name.
    _write_claude(out, [], [project("2" * 8, "another")])
    # Assert: the old document is unchanged, and the new one is in a folder with a part of
    # its own id.
    documents = out / "projects"
    assert (documents / name / "spec.txt").read_text(encoding="utf-8") == "the only copy\n"
    made = documents / f"{name} (22222222)" / "spec.txt"
    assert made.read_text(encoding="utf-8") == "another\n"


# Arrange: both projects in one export, or one after the other. The first is seen by looking
# at the export, the second only by looking at the disk.
@pytest.mark.parametrize("together", [True, False])
def test_a_project_is_not_called_like_the_note_of_another(
    tmp_path: Path, *, together: bool
) -> None:
    """The folder of "plan.md" would be exactly where the note of "plan" is.

    One is a file and the other a folder, so the run stopped with an error.
    """
    # Arrange: two such projects, each with a document that has its name as the text.
    first, second = (
        Project(str(n) * 8, name, docs=(ProjectDoc("spec.txt", name),))
        for n, name in enumerate(["plan", "plan.md"])
    )
    out = tmp_path / "out"
    # Act
    _write_claude(out, [], [first])
    _write_claude(out, [], [first, second] if together else [second])
    # Assert: both documents are there.
    texts = {p.read_text(encoding="utf-8").strip() for p in out.rglob("spec.txt")}
    assert texts == {"plan", "plan.md"}


def test_the_name_made_for_a_project_is_not_taken_either() -> None:
    """A name that convoviz makes up can be a real name as well.

    Adding a part of the id was once taken as enough. A project that is really called "Work
    (22222222)" could then lose its files.
    """
    # Arrange: two projects with one name, and a third whose real name is what the second
    # would get, in another case. What the first would get is taken on the disk.
    first, second = (Project(f"{n * 8}-{n}", "Work") for n in "12")
    literal = Project("3", "work (22222222)")
    # Act: choose the names. The order isn't that of the ids, which must not matter.
    paths = project_paths([literal, second, first], ["Work (11111111)"])
    # Assert: each has a path of its own, and the real name went to the project that has it.
    assert {path: project.id for path, project in paths.items()} == {
        "projects/Work (11111111) (2).md": first.id,
        "projects/Work (22222222) (2).md": second.id,
        "projects/work (22222222).md": literal.id,
    }
