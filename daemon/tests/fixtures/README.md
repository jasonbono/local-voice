# Test fixtures

## `linebreak_corpus.json`: the line-break corpus

70 selections (60 `core`, 10 `stretch`) exactly as Hark receives them (the AX
selected text, or the Cmd-C pasteboard `.string`) from 20+ macOS sources, with
hand-labelled speech units. Built on macOS 27 (Darwin 27.0.0), Chrome 152 and
pdfTeX 1.40.27. Scored by `corpus_score.py`; gated by `test_linebreak_corpus.py`.

```
{id, source, app_bundle_id, grab_path: "ax" | "clipboard", provenance, tier: "core" | "stretch",
 raw, expected_units: [{text, kind, boundary_after}], notes}
```

**Provenance.** Each `provenance` starts with a tag:

| Tag | Meaning |
|---|---|
| `VERIFIED-GENERATED` | produced on a Mac by the real engine: WebKit, Blink, PDFKit (the engine Preview uses), Apple Notes' own NotesShared text model, the AppKit text importers, a real command |
| `VERIFIED-ANALOG` | built by a verified mechanism, with content written by hand |
| `MODELED-FROM-DOCS` | based on documentation or user reports |
| `MODELED` | hand-written from convention, not verified |

All text is self-written for this corpus (articles, notes, emails, papers and
verse are invented; the PDFs were typeset from invented LaTeX/HTML), except:

* `terminal_git_log` and `terminal_python_traceback`: output of this repository
  and of a two-line demo script.
* `terminal_man_page`: the *layout* of `man <page> | col -bx` (5-space flag
  column, 13-space hanging indent, two spaces after '.') with self-written text
  for a fictional option list, replacing the original man page excerpt.
* `safari_blockquote`: a self-written quotation and fictional author, replacing
  a quotation of a real person.

**Labels.** `expected_units[].text` is the unit's content with list, checkbox,
quote and heading markers removed, U+FFFC and citation markers dropped, soft
wraps joined with one space, and line-end hyphenation rejoined
(`infor-\nmation` -> `information`, `well-\nknown` -> `well-known`). Nothing else
is normalized. `boundary_after` is `paragraph` (long pause; always on the last
unit), `sentence` (a sentence-final boundary is required) or `soft` (no
sentence-final fall: table cells inside a row, enjambed verse). `kind` is
informational. `app_bundle_id` and `grab_path` are what the app sends as the
`source` / `via` hints.

**Scoring** (lenient): word tokens of the expected and produced streams are
aligned; a required boundary without a produced `[.!?]` or sentence pause is
*missed*, a produced one inside a unit is *spurious*, and `word- word` in a
chunk is a *dangling hyphen*. Sentence and paragraph strength are not compared.

Labels are never edited to make a test pass.

## `rewrap_paragraphs.json`: paragraphs for the re-wrap properties

* `curated`: two public-domain paragraphs and two self-written ones; every
  monospace re-wrap of them must normalize exactly like the paragraph.
* `pride_and_prejudice`, `origin_of_species`: public-domain paragraphs from
  Jane Austen, *Pride and Prejudice* (1813) and Charles Darwin, *On the Origin
  of Species* (1859), taken from the Project Gutenberg plain-text editions with
  the italics markers removed. They feed the tracked-rate tests in
  `test_properties.py`.
