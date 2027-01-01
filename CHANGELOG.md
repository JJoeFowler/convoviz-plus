# Changelog

User-visible changes. Format: [Keep a Changelog](https://keepachangelog.com),
versions follow [SemVer](https://semver.org).

## Unreleased

### Added

- A `month` layout (`--layout month`, or `layout = "month"` in the config file) puts
  notes in a folder per month inside each year's: `conversations/2026/03/2026-03-14 Title.md`.
  Switching an existing archive to it moves the notes convoviz manages; notes you
  edited or moved stay where they are.
- `name_separator` in the config file sets what goes between the date and the title
  in a note's name. `" -- "` gives `2026-03-14 -- Title.md`, which keeps the date
  apart from titles that already start with one. The default stays a single space.
  It takes up to 16 bytes, and one that is too long or can't go in a file name stops
  the run before anything is written.
- Drawings in ChatGPT's interactive replies, which were left out, are saved as SVG
  pictures in a `drawings` folder beside the note and shown where they were, with their
  captions. One that can't be converted, or that could run a script or load something
  when opened, is kept as its source in a folded block. This adds a dependency,
  [genui-svg-render](https://github.com/JJoeFowler/genui-svg-render), which has none of
  its own.
- Replies that ChatGPT wrote with layout components (`<box>`, `<text>`, `<table-row>`,
  `<Entity value="…"/>`) and that have no Markdown version in the export are turned into
  Markdown. Notes used to show the tags. Tables, titles, captions, lists, links, code
  and charts keep their form; a map or a picture from the web is named where it was, and
  a part that computes what it shows is kept as its source in a folded block.
- When the export no longer says which web page a `<Cite>` tag means, the pages found
  for the reply are listed after it in a folded block.
- Pictures from the web that ChatGPT showed can be put in the notes. They are off by
  default. `--web-pictures` downloads those of older replies from OpenAI's copies
  (`images.openai.com`), and contacts no other site. `--saved-chats FOLDER` takes those of
  newer replies, which the export doesn't say where to find, from chats saved with the
  browser extension AI Chat Exporter, if the whole reply is the same there. They are
  saved in a `web-pictures` folder beside the note, and kept when the address stops
  working or a later export no longer has them.
- A map with a title is named with the places on it as well, and not by its title alone.

### Fixed

- Code in a ChatGPT reply is never changed by the cleanups meant for its text, such as
  the removal of old citation marks.
- A note you edited stays where it is when the layout changes, and so do the files beside
  it. They are also kept when a note can't be written.
- Progress notes in ChatGPT's reasoning keep their drawings and the pages they found.
- Lists of web pictures in a ChatGPT export that gives no position for them were left out.
  They are now put at the reply's picture markers, as links to the pages.
- A note that has to take a distinct name, because another chat on the same day has
  the same title, no longer overwrites a file already on that name: one of your own,
  or a note you moved there. It takes the next free name, `Title (1a2b3c4d) (2).md`.
- A document from ChatGPT's canvas, or another file beside a note, whose name changed only
  in its case is kept and updated. On Windows and macOS it was deleted.
- A project no longer takes over the note and files of another one with the same name that
  the new export doesn't have. Its documents are kept even if you removed its note.
- ChatGPT's tracking mark (`utm_source=chatgpt.com`) is also removed from links that lead to
  a certain place on a page, such as `https://example.com/?utm_source=chatgpt.com#prices`.
- A footnote is no longer missing when the export has an empty entry before the page that it
  means.
- A web picture whose page has no web address is no longer left out. It is linked by its own
  address.
- A ChatGPT message with both old and new source marks keeps all its words, and each footnote
  is where it belongs.
- Two words are no longer joined when the export has a source for a space that isn't at the
  place it names.

## 2.0.1 — 2026-11

### Fixed

- Malformed thinking summaries in a Claude export no longer drop the whole message.
- A malformed `docs` or `memory_files` field in a Claude export no longer aborts the run, and
  `convoviz inspect` no longer crashes on malformed message parts or content references.

## 2.0.0 — 2026-11

### Added

- Claude exports. Pass `conversations-000.zip` from claude.ai's export (or the
  single ZIP older exports came as) and get the same notes, index and charts:
  branches, thinking, cited sources, artifacts and files Claude wrote (with
  their edits replayed, and saved under `artifacts/`), code it ran, connector
  calls, and the text of documents you attached. Claude's export holds no
  uploaded or generated files, so notes name those without linking them.
- ChatGPT and Claude exports can go into one archive. Notes say which
  assistant they're from (`source` property, new "Assistant" column in
  `Conversations.base`), and the charts page names both.
- Claude projects: pass `projects-000.zip` along and each project gets a note
  under `projects/` with its description and instructions, and its knowledge
  documents saved next to it as text.
- Claude memory: pass `memories-000.zip` along for a `Claude memory.md` page
  with what Claude remembered about you.
- The export's other ZIPs (account details, feedback, …) can be passed along
  and are skipped. Passing the export's `manifest-….json` explains which file
  to download instead. `index.md` links the projects and memory pages.
- Run with no path, convoviz also picks up the `projects-000.zip` and
  `memories-000.zip` downloaded within a day of the newest Claude
  `conversations-000.zip` in Downloads.
- `convoviz inspect` reports a Claude export's structure too, in its own
  section.

### Changed

- The assistant's heading and the note's tag follow the assistant ("Claude",
  `claude`). A config file made by 1.0's `config init` sets them to ChatGPT's
  for every note: run `convoviz config init --force` to get the new defaults.
- The default output folder is `~/Documents/Chat Archive`. To keep updating an
  existing archive, pass `-o "~/Documents/ChatGPT Archive"` or set `output` in
  the config file.
- `inspect --json` puts ChatGPT's structure under a `chatgpt` key.
- When a Canvas document, artifact or project is renamed, the file saved under
  its old name is removed (unless you changed it).
- `index.md` is titled "Conversations" instead of naming ChatGPT.
- The charts page counts artifacts and files written separately from Canvas,
  and no longer counts connector calls as code run. Replies whose model the
  export doesn't name (all of Claude's) count under the assistant's name in
  the models chart instead of being left out.

## 1.0.2 — 2026-11

### Fixed

- Progress notes that reasoning models write between thinking steps
  ("Checking the docs…") are folded into the reasoning again. Recent exports
  no longer mark them, so they showed up as part of the answer.
- A turn's reasoning is one folded panel, named by its recap ("Thought for
  12s"), instead of one panel per step.
- Each run of a scheduled task is its own reply, with its own time. Before,
  every run was joined under the first one.
- Inline links whose URL has spaces or brackets no longer break, and lose
  ChatGPT's `utm_source` tag like cited links do.

## 1.0.1 — 2026-11

### Changed

- The end-of-run summary is easier to read: counts get thousands separators,
  the output folder is shown as `~/…`, `index.md` and `insights.html` are
  clickable in terminals that support links, and the first run says how to
  open the archive in Obsidian.
- `convoviz inspect` with no path uses the newest export in Downloads, like
  `convoviz` does.
- Config errors say where a misplaced setting belongs (for example,
  `timezone` goes under `[markdown]`).
- `--help` no longer shows `[default: False]` next to every flag.
- The "When you ask" heatmap in `insights.html` is larger and fills its card.

### Fixed

- The models chart counted reasoning steps and tool calls as separate
  replies, which made reasoning models look busier than they were. Each reply
  now counts once.
- A note that failed to write (a full disk, say) is written on the next run.
  Before, convoviz took it for a note you had deleted and skipped it.
- On macOS and Windows, a title that changed only in case (`chat` to `Chat`)
  no longer deletes the note.
- A damaged file inside the export ZIP is listed as an error and the rest is
  converted. Before, the run stopped with a traceback.
- A cut-short download is reported as such, instead of "Not a ZIP archive".
- Titles with square brackets no longer garble or crash the summary.
- When there are more warnings or errors than the summary lists, it says how
  many were left out.

## 1.0.0 — 2026-11

A complete rewrite for ChatGPT's 2026 export format.

### Added
- Reads every current export layout: split `conversations-NNN.json` with
  `export_manifest.json`, `.dat` attachments, nested Privacy Portal ZIPs,
  multi-part downloads, extracted folders. Several exports can be passed at once.
- `convoviz` with no arguments finds the newest export in Downloads.
- Incremental updates: re-running only rewrites changed conversations and
  renames notes of renamed ones. Notes you edited are kept, notes you moved are
  updated where they are, notes you deleted stay deleted, and files convoviz
  didn't create are never overwritten (`--force` overrides edits and deletions).
- Edited and regenerated replies are kept, folded where they branch
  (`--branches active` for the visible branch only).
- Generated images and files that the export lists only in its file library
  are added to their conversation's note ("Files from this conversation").
- Sources as footnotes, numbered once per conversation; Canvas documents with
  their edits applied; code, output and reasoning folded; generated and
  uploaded images copied with real file extensions.
- `index.md`, an Obsidian `Conversations.base`, and `insights.html` with
  activity, hour-of-week, monthly, model, feature and length charts, and word
  clouds of your prompts: all years, plus one per year showing what set it apart
  (works offline, light and dark; each cloud can be saved as a PNG).
- The default output folder is `~/Documents/ChatGPT Archive`.
- `convoviz inspect [--json]`: an anonymous structure report for bug reports.
- `convoviz config init|path` and a TOML config file.
- Interactive replies are written from their Markdown version instead of
  widget code.
- Charts in replies become tables, and image search results become links to
  their pages.
- Shopping carousels list their products, with prices and shops.
- A reply's "Sources" list keeps the sources it didn't cite inline.
- Generated images and documents that are only in the export's file library
  appear in the message that produced them, when the export kept it.
- A warning when the export's manifest lists files that aren't there, which
  usually means a part of a split download is missing.
- Word clouds leave out filler words in French, Spanish, Portuguese, German,
  Italian and Arabic too, not only English, and an `ignored_words` setting
  leaves out words of your choice.
- `Custom instructions.md` lists every version of your custom instructions,
  with the dates it was in use and the last conversation that used it.
- The final version of each Canvas document is also saved as its own file in
  `canvas/` (`.md`, `.py`, `.html`, …), linked from the note.
- A config file left over from convoviz 0.x gets a message saying how to
  replace it, and `convoviz config init --force` keeps the replaced file as
  `config.toml.bak`.
- Progress notes written while the model thinks are folded into its
  reasoning.
- Drafts ChatGPT shows as cards (emails, posts, documents) appear as labelled
  sections, such as "Email: subject", instead of plain text.

### Fixed
- Conversations rendered only their last message (exports no longer list
  `children`) (#62, #70).
- One malformed or empty entry aborted the whole run (#60, #70).
- Non-Latin titles produced empty or garbled file names (#64).
- Broken emoji (unpaired surrogates) failed to load (#69).
- Footnote numbers restarted, and collided, in every message.
- Generated images get their prompt as a caption when the image itself
  doesn't carry it.
- AVIF images and QuickTime videos stored as `.dat` get the right extension.

### Removed
- Bundled fonts and the matplotlib, wordcloud and NLTK dependencies. Word
  clouds are now drawn by the insights page itself.
- The browser script that downloaded conversations from chatgpt.com directly.
- Python APIs of 0.x (`ConversationCollection`, `run_pipeline`, …); convoviz is
  a command-line tool.
