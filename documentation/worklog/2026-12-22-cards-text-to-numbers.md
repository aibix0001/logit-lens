---
title: "Cards: text to numbers"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#15"]
related_mrs: ["!14"]
---

## What changed

- The 31 concepts of the wing `text-to-numbers` are cards: summary, text, why it
  matters, a formula where one helps, 37 paper references and 21 code references.
- Two additions to the helpers: `ref-pdf --chars N` prints the text of the pages it
  finds, `code-grep --lines A-B` prints a range of a file.
- `documentation/reference/library.md` has the rules for writing a card.

## Why

Step 3 of #12, first wing. It is also the pilot for the other wings: it showed
which sources work with the checker and how long a card should be.

## How

- Every paper section was listed with `ref-toc` and read with `ref-text` before its
  `covers` text was written; every code range was read before its `shows` text.
- The HTML pages on arXiv exist for all papers used here, also the old ones, and
  have stable section anchors. One paper (GPT-2) is linked as a PDF page.
- Results are attributed to their papers in the text ("the authors report").

## Checks

- `uv run python -m lens verify-library`: "392 concepts, 31 cards: structure and
  references verified".
- `uv run pytest`: 97 passed.
- Headless Firefox: a card page shows its text with links, formula, references and
  the links to section and lines; the wing page reports 31 of 31 written; no
  sideways scrolling at 420 px; no console messages.
