"""User configuration: an optional TOML file; command-line flags override it."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, get_args
from unicodedata import normalize
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import platformdirs

from convoviz.fsnames import is_safe_fragment
from convoviz.render import Branches, RenderOptions
from convoviz.writer import DEFAULT_NAME_SEPARATOR, MAX_NAME_SEPARATOR_BYTES, Layout

APP_NAME = "convoviz"

DEFAULT_CONFIG = """\
# convoviz configuration. Every setting is optional; delete what you don't change.
# Command-line flags override these values.

# Where the archive is written. Re-running into the same folder only updates
# what changed and never overwrites notes you edited (unless --force).
output = "{output}"

# "year":  conversations/2026/2026-03-14 Title.md
# "month": conversations/2026/03/2026-03-14 Title.md
# "flat":  conversations/2026-03-14 Title.md
layout = "year"

# What goes between the date and the title in a note's name. " -- " gives
# "2026-03-14 -- Title.md", which keeps the date apart from titles that start
# with a date of their own. Up to 16 bytes, e.g. 16 plain characters. Changing it
# renames the notes convoviz manages on the next run; notes you edited or moved
# keep their names.
name_separator = " "

# Write insights.html (charts of your usage).
insights = true
# Words to leave out of the word clouds, on top of common filler words in
# English, French, Spanish, Portuguese, German, Italian and Arabic.
ignored_words = []

# Download the web pictures that ChatGPT's older replies showed, from OpenAI's copies
# (images.openai.com). This is the only setting that makes convoviz go online.
web_pictures = false
# Folder of chats saved with the browser extension AI Chat Exporter. Web pictures of
# newer replies, which the export doesn't say where to find, are taken from there.
# saved_chats = "~/Downloads/AI Chats"

[markdown]
user_label = "You"
# Heading of the assistant's turns. Default: its name, "ChatGPT" or "Claude".
# assistant_label = "AI"
# Show the time of each turn next to its heading.
timestamps = true
# "all": edited/regenerated alternatives are kept, folded at the point they diverge.
# "active": only the branch you last saw (for Claude: the most recent one).
branches = "all"
# Include the model's reasoning summaries (folded).
reasoning = true
# Include code the assistant ran, its output, and quoted web pages (folded).
tool_calls = true
# Tags on every note. Default: where it comes from, "chatgpt" or "claude".
# tags = ["ai-chat"]
# IANA time zone for dates, e.g. "Europe/Paris". Empty: this computer's time zone.
timezone = ""
"""


class ConfigError(Exception):
    """The configuration file is invalid."""


def default_output() -> Path:
    """``~/Documents/Chat Archive`` (or the platform's equivalent)."""
    return Path(platformdirs.user_documents_dir()) / "Chat Archive"


def config_path() -> Path:
    """Location of the user's config file."""
    return Path(platformdirs.user_config_dir(APP_NAME, appauthor=False)) / "config.toml"


@dataclass(frozen=True, slots=True)
class Config:
    """The settings of one run, from the config file and the command line.

    They are read once and don't change. A setting from the file is checked when it is read,
    so a value that can't be used never gets here from there.

    Attributes:
        output: The folder that the archive is written to.
        layout: How the notes are sorted into folders.
        name_separator: What stands between the date and the title in the name of a note.
        insights: Whether the page with the charts is written.
        ignored_words: Words to leave out of the word clouds, in small letters.
        web_pictures: Whether web pictures may be downloaded. Off by default, because it is
            the only thing that makes convoviz go online.
        saved_chats: A folder of chats saved with the browser extension AI Chat Exporter, to
            take web pictures from, or None. The command line checks that it exists.
        render: The settings under ``[markdown]``, which only the notes need.
    """

    output: Path = field(default_factory=default_output)
    layout: Layout = "year"
    name_separator: str = DEFAULT_NAME_SEPARATOR
    insights: bool = True
    ignored_words: frozenset[str] = frozenset()
    web_pictures: bool = False
    saved_chats: Path | None = None
    render: RenderOptions = field(default_factory=RenderOptions)

    def with_overrides(self, **changes: Any) -> Config:
        """Apply command-line values (``None`` means "not given")."""
        top = {k: v for k, v in changes.items() if v is not None and k in _TOP_KEYS}
        render = {k: v for k, v in changes.items() if v is not None and k not in _TOP_KEYS}
        config = replace(self, **top)
        if render:
            config = replace(config, render=replace(config.render, **render))
        return config


# The settings that stand at the top of the file. ``with_overrides`` uses this too, to tell
# them from those of ``render``, so a new one has to be added here.
_TOP_KEYS = frozenset(
    {
        "output",
        "layout",
        "name_separator",
        "insights",
        "ignored_words",
        "web_pictures",
        "saved_chats",
    }
)
_MARKDOWN_KEYS = frozenset(
    {
        "user_label",
        "assistant_label",
        "timestamps",
        "reasoning",
        "tool_calls",
        "branches",
        "tags",
        "timezone",
    }
)
# Settings that only existed in 0.x config files.
_LEGACY_KEYS = frozenset(
    {"output_folder", "folder_organization", "outputs", "conversation", "wordcloud", "graph"}
)


def load_config(path: Path | None = None) -> Config:
    """Read the config file if it exists; defaults otherwise."""
    path = path or config_path()
    if not path.exists():
        return Config()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    return _from_dict(data, path)


def _from_dict(data: dict[str, Any], path: Path) -> Config:
    """Check the settings of a config file, one by one.

    Any mistake stops the run before anything is written. A setting that is ignored without
    a word, such as one with a typing error, would only be noticed when the notes are wrong.

    Texts are tidied on the way: the separator is brought to the NFC form before its bytes
    are counted, tags and ignored words that are empty are left out, and an empty
    ``timezone`` means the computer's own.

    Args:
        data: What the file says.
        path: The file, for the messages.

    Returns:
        The settings, with the default for each that the file doesn't have.

    Raises:
        ConfigError: If a setting isn't known, is in the wrong part of the file, or has a
            value that can't be used. Also for a file of version 0.x, with how to replace
            it.
    """

    def fail(message: str) -> ConfigError:
        return ConfigError(f"{path}: {message}")

    if set(data) & _LEGACY_KEYS and not set(data) & {*_TOP_KEYS, "markdown"}:
        raise fail(
            "this is a convoviz 0.x config file, and the settings changed in 1.0. "
            "Run `convoviz config init --force` to replace it (the old file is kept "
            "next to it as config.toml.bak)."
        )
    unknown = set(data) - {*_TOP_KEYS, "markdown"}
    if misplaced := sorted(unknown & _MARKDOWN_KEYS):
        raise fail(f"{', '.join(misplaced)} belongs under [markdown]")
    if unknown:
        raise fail(f"unknown setting(s): {', '.join(sorted(unknown))}")
    config = Config()
    if "output" in data:
        if not isinstance(data["output"], str) or not data["output"].strip():
            raise fail("output must be a folder path")
        config = replace(config, output=Path(data["output"]).expanduser())
    if "layout" in data:
        if data["layout"] not in get_args(Layout):
            raise fail(f"layout must be one of {', '.join(get_args(Layout))}")
        config = replace(config, layout=data["layout"])
    if "name_separator" in data:
        separator = data["name_separator"]
        if not isinstance(separator, str) or not is_safe_fragment(separator):
            raise fail(
                'name_separator must be text that can go in a file name, e.g. " -- "'
                " (not empty, no control or invisible characters,"
                ' and none of < > : " / \\ | ? * [ ] # ^)'
            )
        separator = normalize("NFC", separator)
        if len(separator.encode()) > MAX_NAME_SEPARATOR_BYTES:
            raise fail(
                f"name_separator must be at most {MAX_NAME_SEPARATOR_BYTES} bytes"
                " (in UTF-8: a plain character is one, an accented one usually two)"
            )
        config = replace(config, name_separator=separator)
    if "insights" in data:
        config = replace(config, insights=_bool(data["insights"], "insights", fail))
    if "web_pictures" in data:
        config = replace(config, web_pictures=_bool(data["web_pictures"], "web_pictures", fail))
    if "saved_chats" in data:
        # An empty text would mean the current folder, which nobody asks for by leaving it
        # empty.
        if not isinstance(data["saved_chats"], str) or not data["saved_chats"].strip():
            raise fail("saved_chats must be a folder path")
        config = replace(config, saved_chats=Path(data["saved_chats"]).expanduser())
    if "ignored_words" in data:
        words = data["ignored_words"]
        if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
            raise fail('ignored_words must be a list of words, e.g. ["foo", "bar"]')
        ignored = frozenset(w.strip().lower().replace("’", "'") for w in words if w.strip())
        config = replace(config, ignored_words=ignored)

    markdown = data.get("markdown", {})
    if not isinstance(markdown, dict):
        raise fail("[markdown] must be a table")
    options: dict[str, Any] = {}
    for key in ("user_label", "assistant_label"):
        if key in markdown:
            if not isinstance(markdown[key], str) or not markdown[key].strip():
                raise fail(f"markdown.{key} must be a non-empty string")
            options[key] = markdown[key].strip()
    for key in ("timestamps", "reasoning", "tool_calls"):
        if key in markdown:
            options[key] = _bool(markdown[key], f"markdown.{key}", fail)
    if "branches" in markdown:
        if markdown["branches"] not in get_args(Branches):
            raise fail(f"markdown.branches must be one of {', '.join(get_args(Branches))}")
        options["branches"] = markdown["branches"]
    if "tags" in markdown:
        tags = markdown["tags"]
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise fail("markdown.tags must be a list of strings")
        options["tags"] = tuple(t.strip() for t in tags if t.strip())
    if markdown.get("timezone"):
        options["timezone"] = parse_timezone(markdown["timezone"], fail)
    unknown_md = set(markdown) - _MARKDOWN_KEYS
    if misplaced := sorted(unknown_md & _TOP_KEYS):
        raise fail(f"{', '.join(misplaced)} belongs above [markdown], at the top of the file")
    if unknown_md:
        raise fail(f"unknown markdown setting(s): {', '.join(sorted(unknown_md))}")
    return replace(config, render=replace(config.render, **options))


def _bool(value: object, name: str, fail: Any) -> bool:
    if not isinstance(value, bool):
        raise fail(f"{name} must be true or false")
    return value


def parse_timezone(name: object, fail: Any = ConfigError) -> ZoneInfo:
    """An IANA time zone, or a clear error."""
    if not isinstance(name, str):
        raise fail('timezone must be a string such as "Europe/Paris"')
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise fail(f'unknown time zone {name!r}; use a name such as "Europe/Paris"') from exc


def write_default_config(path: Path) -> None:
    """Create a commented config file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    output = default_output().as_posix()
    path.write_text(DEFAULT_CONFIG.format(output=output), encoding="utf-8")
