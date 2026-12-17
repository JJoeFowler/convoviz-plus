from __future__ import annotations

import re
import tomllib
from typing import TYPE_CHECKING

import pytest

from convoviz.config import DEFAULT_CONFIG, Config, ConfigError, load_config, write_default_config

if TYPE_CHECKING:
    from pathlib import Path


def test_missing_file_gives_defaults(tmp_path: Path) -> None:
    assert load_config(tmp_path / "none.toml") == Config()


def test_default_config_file_matches_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    write_default_config(path)
    tomllib.loads(path.read_text())
    loaded = load_config(path)
    defaults = Config()
    assert loaded.render == defaults.render
    assert (loaded.layout, loaded.name_separator, loaded.insights, loaded.output) == (
        defaults.layout,
        defaults.name_separator,
        defaults.insights,
        defaults.output,
    )
    assert defaults.name_separator == " "
    assert "{output}" in DEFAULT_CONFIG


def test_values_are_read(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text(
        'output = "~/notes"\nlayout = "flat"\nignored_words = [" Foo ", "BAR"]\n[markdown]\nbranches = "active"\n'
        'tags = ["ai", "chatgpt"]\ntimezone = "Europe/Paris"\nuser_label = "Me"\n'
    )
    config = load_config(path)
    assert config.layout == "flat"
    assert config.ignored_words == {"foo", "bar"}
    assert config.output.name == "notes"
    assert "~" not in str(config.output)
    assert config.render.branches == "active"
    assert config.render.tags == ("ai", "chatgpt")
    assert str(config.render.timezone) == "Europe/Paris"
    assert config.render.user_label == "Me"


@pytest.mark.parametrize(
    "content",
    [
        "layout = 'tree'",
        "name_separator = ''",
        "name_separator = ' / '",
        "name_separator = 3",
        "name_separator = [' -- ']",
        "name_separator = { a = ' -- ' }",
        'name_separator = " \\u200b "',
        'name_separator = " \\t "',
        "colour = 1",
        "ignored_words = 'foo'",
        "[markdown]\nbranches = 'some'",
        "[markdown]\ntimestamps = 'yes'",
        "[markdown]\ntimezone = 'Mars/Olympus'",
        "[markdown]\nfoo = 1",
        "not toml at all [",
    ],
)
def test_invalid_values_are_rejected(tmp_path: Path, content: str) -> None:
    path = tmp_path / "c.toml"
    path.write_text(content)
    with pytest.raises(ConfigError):
        load_config(path)


def test_overrides() -> None:
    config = Config().with_overrides(layout="flat", branches="active", output=None)
    assert config.layout == "flat"
    assert config.render.branches == "active"


def test_name_separator_is_read(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text("name_separator = ' -- '")
    assert load_config(path).name_separator == " -- "


@pytest.mark.parametrize(
    ("separator", "accepted"),
    [
        ("-" * 16, True),
        ("é" * 8, True),  # 16 bytes
        ("-" * 17, False),
        (" " + "é" * 8, False),  # 17 bytes
        ("-" * 300, False),
    ],
)
def test_name_separator_is_limited_to_16_bytes(
    tmp_path: Path, separator: str, accepted: bool
) -> None:
    path = tmp_path / "c.toml"
    path.write_text(f'name_separator = "{separator}"', encoding="utf-8")

    if accepted:
        assert load_config(path).name_separator == separator
    else:
        with pytest.raises(ConfigError, match="name_separator must be at most 16 bytes"):
            load_config(path)


def test_name_separator_is_normalized_to_nfc(tmp_path: Path) -> None:
    # "e" followed by a combining acute accent reads the same as "é".
    path = tmp_path / "c.toml"
    path.write_text('name_separator = " e\\u0301 "')

    separator = load_config(path).name_separator

    assert separator == " \u00e9 "


@pytest.mark.parametrize("layout", ["year", "month", "flat"])
def test_every_layout_is_accepted(tmp_path: Path, layout: str) -> None:
    path = tmp_path / "c.toml"
    path.write_text(f"layout = '{layout}'")
    assert load_config(path).layout == layout


@pytest.mark.parametrize(
    ("content", "hint"),
    [
        ("timezone = 'Europe/Paris'", "timezone belongs under [markdown]"),
        ("[markdown]\nlayout = 'flat'", "layout belongs above [markdown]"),
        ("[markdown]\ntimezone = 'Mars'", 'such as "Europe/Paris"'),
    ],
)
def test_errors_say_how_to_fix_them(tmp_path: Path, content: str, hint: str) -> None:
    path = tmp_path / "c.toml"
    path.write_text(content)
    with pytest.raises(ConfigError, match=re.escape(hint)):
        load_config(path)
