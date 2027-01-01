"""Command-line interface."""

from __future__ import annotations

import logging
import re
import sys
import time
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import orjson
import platformdirs
from cyclopts import App, Parameter
from rich.console import Console
from rich.logging import RichHandler
from rich.markup import escape
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
)
from rich.prompt import Confirm

from convoviz import claude
from convoviz.census import census
from convoviz.config import (
    ConfigError,
    config_path,
    load_config,
    parse_timezone,
    write_default_config,
)
from convoviz.diagnostics import Diagnostics
from convoviz.insights import render_insights
from convoviz.load import load_export
from convoviz.pictures import WebPictures
from convoviz.render import Branches  # noqa: TC001 - cyclopts reads annotations at runtime
from convoviz.source import (
    ExportSource,
    SourceError,
    claude_companions,
    find_recent_exports,
    group_inputs,
    make_workdir,
    with_sibling_parts,
)
from convoviz.stats import compute
from convoviz.writer import Layout, Writer

if TYPE_CHECKING:
    from collections.abc import Callable

    from convoviz.config import Config
    from convoviz.writer import WriteReport

ISSUES_URL = "https://github.com/mohamed-chs/convoviz/issues"

console = Console(highlight=False, soft_wrap=True)
err = Console(stderr=True, highlight=False, soft_wrap=True)


def _version() -> str:
    try:
        return version("convoviz")
    except PackageNotFoundError:  # pragma: no cover
        return "unknown"


app = App(
    name="convoviz",
    help="Turn your ChatGPT or Claude data export into a Markdown archive and usage charts.",
    version=_version,
    help_format="markdown",
)
config_app = App(name="config", help="Show or create the configuration file.")
app.command(config_app)


class UsageError(Exception):
    """A problem the user can fix; printed without a traceback."""


@app.default
def convert(
    exports: Annotated[list[Path] | None, Parameter(name="EXPORT")] = None,
    /,
    *,
    # None means that it wasn't given, here and down to ``saved_chats``, so that the config
    # file decides.
    output: Annotated[Path | None, Parameter(name=["--output", "-o"])] = None,
    layout: Layout | None = None,
    branches: Branches | None = None,
    timezone: str | None = None,
    insights: bool | None = None,
    web_pictures: bool | None = None,
    saved_chats: Path | None = None,
    force: Annotated[bool, Parameter(negative="", show_default=False)] = False,
    yes: Annotated[bool, Parameter(name=["--yes", "-y"], negative="", show_default=False)] = False,
    quiet: Annotated[
        bool, Parameter(name=["--quiet", "-q"], negative="", show_default=False)
    ] = False,
    verbose: Annotated[
        int, Parameter(name=["--verbose", "-v"], count=True, show_default=False)
    ] = 0,
    config: Path | None = None,
) -> int:
    """Convert a ChatGPT or Claude export into Markdown notes.

    Re-running with a newer export updates the archive in place: only changed
    conversations are rewritten, and notes you edited are kept.

    Parameters
    ----------
    exports
        The export: the ZIP(s) from the export email (ChatGPT may split it into
        parts; Claude's conversations-000.zip is the one that matters), an
        extracted folder, or conversations.json. Several exports, even from both
        assistants, go into one archive. Default: the newest export in Downloads.
    output
        Folder to write the archive to. Default: from the config file, else
        ~/Documents/Chat Archive.
    layout
        "year" puts notes in one folder per year; "month" in a folder per month
        inside each year's (2026/03); "flat" in a single folder.
    branches
        "all" keeps edited/regenerated alternatives (folded); "active" keeps only
        the branch you last viewed.
    timezone
        IANA time zone for dates (e.g. Europe/Paris). Default: this computer's.
    insights
        Write insights.html with charts of your usage.
    web_pictures
        Download the web pictures that ChatGPT's older replies showed, from
        OpenAI's copies. Nothing else makes convoviz go online.
    saved_chats
        Folder of chats saved with the browser extension AI Chat Exporter, to take
        the web pictures of newer replies from.
    force
        Overwrite notes and files you edited since the last run, and recreate
        notes you deleted.
    yes
        Don't ask for confirmation.
    quiet
        Only print errors.
    verbose
        Log details while running (repeat for more).
    config
        Use this config file instead of the default one.
    """
    _setup_logging(verbose)
    try:
        settings = load_config(config).with_overrides(
            output=output.expanduser() if output else None,
            layout=layout,
            insights=insights,
            web_pictures=web_pictures,
            saved_chats=saved_chats.expanduser() if saved_chats else None,
            branches=branches,
            timezone=parse_timezone(timezone) if timezone else None,
        )
        _check_output(settings.output)
        _check_saved_chats(settings.saved_chats)
        paths = _resolve_inputs(exports, assume_yes=yes, quiet=quiet)
        return _run(paths, settings, force=force, quiet=quiet)
    except (UsageError, SourceError, ConfigError) as exc:
        err.print(f"[red]Error:[/] {escape(str(exc))}")
        return 2
    except OSError as exc:
        # Permissions, a full disk, a vanished folder: say what failed, no traceback.
        where = f" ({exc.filename})" if exc.filename else ""
        err.print(f"[red]Error:[/] {escape(f'{exc.strerror or exc}{where}')}")
        return 1
    except KeyboardInterrupt:
        err.print("\nInterrupted. Run the same command again to finish; nothing is lost.")
        return 130


@app.command(name="inspect")
def inspect_export(
    exports: Annotated[list[Path] | None, Parameter(name="EXPORT")] = None,
    /,
    *,
    json: Annotated[bool, Parameter(negative="", show_default=False)] = False,
) -> int:
    """Describe an export's structure, anonymously, for bug reports.

    Lists only field names, type tags and counts: never titles, message text,
    links, file names or ids. Paste the --json output into a GitHub issue.

    Parameters
    ----------
    exports
        The export ZIP(s), folder, or conversations.json. Default: the newest
        export in Downloads.
    json
        Print machine-readable JSON.
    """
    try:
        # Read-only, so no confirmation; stderr keeps --json output clean.
        paths = _resolve_inputs(exports, assume_yes=True, quiet=False, out=err)
        with make_workdir() as workdir:
            report = census(_open_sources(paths, Path(workdir)))
    except (UsageError, SourceError) as exc:
        err.print(f"[red]Error:[/] {escape(str(exc))}")
        return 2
    except OSError as exc:
        where = f" ({exc.filename})" if exc.filename else ""
        err.print(f"[red]Error:[/] {escape(f'{exc.strerror or exc}{where}')}")
        return 1
    if json:
        sys.stdout.write(orjson.dumps(report, option=orjson.OPT_INDENT_2).decode() + "\n")
        return 0
    _print_tree(report)
    console.print(f"\nShare this with [bold]convoviz inspect --json[/] in an issue: {ISSUES_URL}")
    return 0


def _print_tree(data: dict[str, object], indent: int = 0) -> None:
    pad = "  " * indent
    for key, value in data.items():
        if isinstance(value, dict):
            console.print(f"{pad}{key}:", style="bold", markup=False)
            _print_tree(value, indent + 1)
        else:
            console.print(f"{pad}{key}: {value}", markup=False)


@config_app.command(name="path")
def config_show_path() -> None:
    """Print where the config file is (or would be)."""
    path = config_path()
    console.print(f"{path}{'' if path.exists() else '  (not created yet)'}", markup=False)


@config_app.command(name="init")
def config_init(
    *, force: Annotated[bool, Parameter(negative="", show_default=False)] = False
) -> int:
    """Create a commented config file with every setting.

    Parameters
    ----------
    force
        Replace an existing config file (it is kept as ``config.toml.bak``).
    """
    path = config_path()
    if path.exists() and not force:
        err.print(f"[yellow]{escape(str(path))} already exists.[/] Use --force to replace it.")
        return 1
    if path.exists():
        backup = path.with_name(path.name + ".bak")
        path.replace(backup)
        console.print(f"Kept the old file as {backup}", markup=False)
    write_default_config(path)
    console.print(f"Created {path}", markup=False)
    return 0


# --------------------------------------------------------------------------- run


def _setup_logging(verbose: int) -> None:
    # By default nothing is logged: the end-of-run summary reports warnings and errors.
    level = {0: logging.CRITICAL + 1, 1: logging.INFO}.get(verbose, logging.DEBUG)
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[RichHandler(console=err, show_time=False, show_path=False)],
        force=True,
    )


def _open_sources(paths: list[Path], workdir: Path) -> list[ExportSource]:
    """One source per export (split parts together), newest export first."""
    groups = sorted(group_inputs(paths), key=lambda g: _mtime(g[0]), reverse=True)
    return [ExportSource.open_many(g, workdir / f"export-{i}") for i, g in enumerate(groups)]


def _usable_sources(sources: list[ExportSource], *, quiet: bool) -> list[ExportSource]:
    """The sources convoviz can read; the rest are skipped, or explained if all are.

    Claude's export comes as one ZIP per category, so passing all of them is
    normal: projects and memory are read, the others skipped. Conversations
    are required.
    """
    if not any(s.has_conversation_data() for s in sources):
        raise UsageError(_no_conversations(sources[0]))
    usable = [s for s in sources if s.has_conversation_data() or claude.has_extras(s)]
    skipped = [s for s in sources if s not in usable]
    if skipped and not quiet:
        names = escape(", ".join(Path(s.label).name for s in skipped))
        console.print(f"[dim]Skipped (nothing convoviz reads): {names}[/]")
    return usable


def _no_conversations(source: ExportSource) -> str:
    if any(_CLAUDE_MANIFEST_RE.match(m.name) for m in source):
        return (
            f"{source.label} is the list of files in a Claude export, not the export itself.\n"
            "Download conversations-000.zip from the links in the export email or on the\n"
            "download page (they expire after 24 hours) and pass that ZIP instead."
        )
    if claude.has_extras(source):
        return (
            f"{source.label} holds Claude projects or memory but no conversations.\n"
            "Pass conversations-000.zip along with it."
        )
    return f"{source.label} doesn't contain conversations (no conversations.json)."


_CLAUDE_MANIFEST_RE = re.compile(r"(?i)^manifest-.+\.json$")


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _resolve_inputs(
    exports: list[Path] | None, *, assume_yes: bool, quiet: bool, out: Console = console
) -> list[Path]:
    if exports:
        return [p.expanduser() for p in exports]
    downloads = Path(platformdirs.user_downloads_dir())
    found = find_recent_exports(downloads)
    if not found:
        raise UsageError(
            f"No export found in {downloads}. Pass the path to the export ZIP, e.g.\n"
            "  convoviz ~/Downloads/chatgpt-export.zip\n"
            "Request one in ChatGPT: Settings → Data controls → Export data.\n"
            "In Claude: Settings → Privacy → Export data."
        )
    newest = found[0]
    paths = with_sibling_parts(newest) + claude_companions(newest)
    if not quiet:
        age = _age(newest)
        names = escape(", ".join(p.name for p in paths))
        out.print(f"Found export: [bold]{names}[/] ({age})")
    if not assume_yes and sys.stdin.isatty() and not Confirm.ask("Use it?", default=True):
        raise UsageError("Cancelled. Pass the export path explicitly.")
    return [newest, *claude_companions(newest)]


def _check_output(output: Path) -> None:
    if output.exists() and not output.is_dir():
        raise UsageError(f"The output {output} is a file; pass a folder.")


def _check_saved_chats(folder: Path | None) -> None:
    """Stop if the folder of saved chats isn't there.

    Without this, a typing error in its name would only show up as pictures that are
    missing, after the whole run.

    Args:
        folder: What the user gave, or None if nothing was given.

    Raises:
        UsageError: If it is no folder. The run ends before the export is read or anything
            is written.
    """
    if folder is not None and not folder.is_dir():
        raise UsageError(f"There is no folder {folder} to take saved chats from.")


def _age(path: Path) -> str:
    seconds = max(0.0, time.time() - path.stat().st_mtime)
    if seconds < 90:
        return "just now"
    if seconds < 3600:
        return f"{round(seconds / 60)} min ago"
    if seconds < 86400:
        return f"{_plural(int(seconds // 3600), 'hour')} ago"
    days = int(seconds // 86400)
    return "yesterday" if days == 1 else f"{days} days ago"


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _display(path: Path) -> str:
    """``path`` with the home folder shortened to ``~``."""
    try:
        return f"~/{path.resolve().relative_to(Path.home().resolve()).as_posix()}"
    except ValueError:
        return str(path)


def _file_link(path: Path, label: str) -> str:
    """A clickable file name in terminals that support links."""
    return f"[link={path.resolve().as_uri()}]{label}[/link]"


def _run(paths: list[Path], settings: Config, *, force: bool, quiet: bool) -> int:
    """Convert the exports, and say what was done.

    The page with the charts is made before the notes are written and handed to the writer,
    so that it counts as one of the archive's files.

    Args:
        paths: The exports, which were found or given.
        settings: All settings of this run. Web pictures are looked for in any case, since
            those that are saved already are used without any option.
        force: Whether files that the user changed may be replaced.
        quiet: Whether only errors are printed.

    Returns:
        The exit code: 1 if an error was reported, such as a conversation that could not be
        converted, else 0. What could be converted is written either way.

    Raises:
        UsageError: If none of the exports has conversations.
        SourceError: If an export can't be opened.
        OSError: If a page of the account or the index can't be written. An error in a
            single note is only reported.
    """
    diagnostics = Diagnostics()
    started = time.monotonic()
    with make_workdir() as workdir:
        sources = _usable_sources(_open_sources(paths, Path(workdir)), quiet=quiet)
        with nullcontext() if quiet else console.status("Reading export…"):
            export = load_export(sources, diagnostics)
        writer = Writer(
            settings.output,
            settings.render,
            diagnostics,
            layout=settings.layout,
            name_separator=settings.name_separator,
            force=force,
            pictures=WebPictures(
                diagnostics, online=settings.web_pictures, saved_chats=settings.saved_chats
            ),
        )
        progress = Progress(
            TextColumn("Writing notes"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            console=console,
            disable=quiet,
            transient=True,
        )
        extra: dict[str, bytes] = {}
        if settings.insights:
            stats = compute(export.conversations, settings.render.timezone, settings.ignored_words)
            extra["insights.html"] = render_insights(stats).encode()
        with progress:
            task = progress.add_task("notes", total=len(export.conversations))
            report = writer.write(
                export, progress=lambda _: progress.advance(task), extra_files=extra
            )
    if not quiet:
        _summary(report, diagnostics, settings, time.monotonic() - started)
    else:
        _messages(err.print, "[red]error:[/]", diagnostics.errors, 10)
    return 1 if diagnostics.errors else 0


def _summary(
    report: WriteReport, diagnostics: Diagnostics, settings: Config, seconds: float
) -> None:
    """Print what the run did, and what the user may want to do next.

    The lines come in this order. Those with nothing to say are left out, except the first
    two and the page to start with, so an ordinary second run is short:

    1. How many notes there are, where, and how long it took.
    2. How many are new, updated, renamed and unchanged.
    3. Attachments that were copied or aren't in the export, and then web pictures.
    4. Edited notes that lack something newer, with the first 5 paths. Then how many other
       edited notes and how many deleted ones were left alone.
    5. How many files were removed, and the names of all that were left alone.
    6. The page to start with, and a hint about Obsidian if every note is new.
    7. How many records were skipped, up to 5 warnings and up to 10 errors.
    8. Up to 6 kinds of content that aren't known. If there are any, or an error, where to
       report it.

    Args:
        report: What the writer did.
        diagnostics: What went wrong or wasn't known, and the counts of pictures.
        settings: The settings of this run.
        seconds: How long it took.
    """
    say = lambda text: console.print(text, soft_wrap=True)  # noqa: E731 - local shorthand
    where = f"[bold]{escape(_display(settings.output))}[/]"
    total = _plural(report.total_notes, "conversation")
    say(f"[bold green]✓[/] {total} in {where} ({seconds:.1f}s)")
    counts = [
        (report.created, "new"),
        (report.updated, "updated"),
        (report.moved, "renamed"),
        (report.unchanged, "unchanged"),
    ]
    say(
        "  " + " · ".join(f"{n:,} {label}" for n, label in counts if n)
        if any(n for n, _ in counts)
        else "  nothing to write"
    )
    files = []
    if copied := report.attachments_copied:
        files.append(f"{_plural(copied, 'attachment')} copied")
    if missing := report.attachments_missing:
        files.append(f"{_plural(missing, 'attachment')} not in the export")
    if files:
        say("  " + " · ".join(files))
    _picture_summary(say, report, diagnostics)
    if report.kept_edits:
        say(
            f"  [yellow]{_plural(len(report.kept_edits), 'note')} you edited "
            f"{'has' if len(report.kept_edits) == 1 else 'have'} newer messages in this export.[/] "
            "Your version was kept (--force replaces it):"
        )
        for path in report.kept_edits[:5]:
            say(f"    {escape(path)}")
        if len(report.kept_edits) > 5:
            say(f"    … and {len(report.kept_edits) - 5} more")
    if report.edited_current:
        n = report.edited_current
        say(f"  [dim]{_plural(n, 'note')} you edited {'was' if n == 1 else 'were'} left as is.[/]")
    if report.deleted_skipped:
        say(
            f"  [dim]{_plural(report.deleted_skipped, 'note')} you deleted "
            f"{'was' if report.deleted_skipped == 1 else 'were'} not recreated "
            "(--force brings them back).[/]"
        )
    if report.removed_files:
        files = _plural(report.removed_files, "file")
        say(f"  Removed {files} for renamed documents or projects")
    if report.kept_files:
        names = escape(", ".join(report.kept_files))
        say(
            f"  [yellow]Left {names} alone[/]: changed since convoviz wrote it, or not "
            "convoviz's. Delete or rename it to get a fresh copy."
        )
    index = _file_link(settings.output / "index.md", "index.md")
    if settings.insights:
        charts = _file_link(settings.output / "insights.html", "insights.html")
        say(f"  Open {charts} for your charts, or browse {index}.")
    else:
        say(f"  Start with {index}.")
    if report.created and report.created == report.total_notes:
        say("  [dim]To read it in Obsidian: Open folder as vault, then choose this folder.[/]")
    if diagnostics.skipped:
        n = len(diagnostics.skipped)
        say(f"  [dim]Skipped {n:,} empty or unusable record{'' if n == 1 else 's'}.[/]")
    _messages(say, "  [yellow]warning:[/]", diagnostics.warnings, 5)
    _messages(say, "  [red]error:[/]", diagnostics.errors, 10)
    if diagnostics.unknown or diagnostics.errors:
        kinds = escape(", ".join(sorted(diagnostics.unknown)[:6]))
        if kinds:
            say(f"  [dim]Content convoviz doesn't know yet ({kinds}) was shown as plain text.[/]")
        say(
            "  [dim]If something looks wrong, run `convoviz inspect --json` and share "
            f"the output (it contains no personal data) at {ISSUES_URL}[/]"
        )


def _picture_summary(
    say: Callable[[str], None], report: WriteReport, diagnostics: Diagnostics
) -> None:
    """Say how many web pictures are shown, and name notes that still miss some.

    The notes are named because the user can do something about it: save these chats with
    the browser extension. A run without the options for web pictures counts none, so
    nothing is printed then.

    Args:
        say: Prints one line.
        report: Has the paths of the notes with missing pictures.
        diagnostics: Has the two counts.
    """
    shown, missing = (diagnostics.counters[k] for k in ("web_pictures", "missing_web_pictures"))
    if shown:
        say(f"  {_plural(shown, 'web picture')} shown")
    if missing:
        notes = report.without_pictures
        say(f"  [dim]{_plural(missing, 'web picture')} not available, in:[/]")
        for path in notes[:10]:
            say(f"    [dim]{escape(path)}[/]")
        if len(notes) > 10:
            say(f"    [dim]… and {len(notes) - 10} more[/]")


def _messages(say: Callable[[str], None], label: str, messages: list[str], limit: int) -> None:
    for message in messages[:limit]:
        say(f"{label} {escape(message)}")
    if len(messages) > limit:
        say(f"{label} … and {len(messages) - limit:,} more (run with -v to see them all)")


def main() -> None:
    """Entry point for the ``convoviz`` script."""
    result = app()
    sys.exit(result if isinstance(result, int) else 0)
