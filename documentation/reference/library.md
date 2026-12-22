---
title: "The library: content, checker, pages, settings"
type: reference
status: active
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#13", "#15", "#21", "#24", "#26"]
related_mrs: ["!12", "!14", "!21", "!24", "!26"]
---

## Overview

Lens is a library of how large language models work. A **card** explains one
concept: what it is, what to know first, and the paper section and the code where
it is shown. An **exhibit** is a live experiment on a real model; a card links to
one where a run is possible. The four pages on GPT-2 small are the first exhibits.

| Part | File | Job |
|---|---|---|
| Content | `library/` | Wings, exhibits and one TOML file per concept |
| Loader | `lens/library.py` | Reads the files, checks the structure, builds the index and the cards |
| Reference checker | `lens/refcheck.py` | Checks paper and code references against their sources; helpers for writing them |
| Providers | `lens/providers.py` | Store for remote providers with an OpenAI-compatible API |
| Pages | `frontend/src/lib/library/` | Home, wing with map, card, search, exhibits list, settings |
| Routing | `frontend/src/lib/router.svelte.ts` | The page comes from the address after `#/` |

## Usage

### Content files

```text
library/wings.toml                 [[wings]] id, title, blurb; the order of the home page
library/exhibits.toml              [[exhibits]] id, title, blurb; the id is the address #/x/<id>
library/<wing>/<concept>.toml      one concept; the file name is its id
```

A concept file:

```toml
title = "Scaled dot-product attention"
aka = ["self-attention"]           # other names; found by the search
needs = ["residual-stream"]        # ids of concepts to know first, from any wing
order = 10                         # optional: earlier among concepts that are equally ready
status = "card"                    # "stub" (default) or "card"
exhibit = "lens/heads"             # optional: id from exhibits.toml
summary = "One or two sentences."
body = """Paragraphs, separated by an empty line."""
why = """Why it matters."""
formula = ["Attention(Q, K, V) = softmax(Q Kᵀ / sqrt(d_k)) V"]   # plain text, one line each

[[papers]]
paper = "Attention Is All You Need"
authors = "Vaswani et al."
year = 2017
section = "3.2.1 Scaled Dot-Product Attention"    # the heading, exactly as on the page
covers = "What this section shows."
url = "https://arxiv.org/html/1706.03762v7#S3.SS2.SSS1"

[[code]]
repo = "karpathy/nanoGPT"
commit = "3adf61e154c3fe3fca428ad6bc3818b27a3b8291"   # full hash, never a branch
path = "model.py"
lines = [29, 76]
symbol = "class CausalSelfAttention"              # text that stands within those lines
shows = "What these lines show."
```

In `summary`, `body` and `why`, `[[concept-id]]` and `[[concept-id|words]]` link to
another card and backticks set code. A **stub** needs only a title; it fixes the
place of a concept (wing and prerequisites) before its card is written. A **card**
needs summary, body and at least one paper reference.

### Writing a reference

A reference is written from the source, not from memory:

```bash
uv run python -m lens ref-toc https://arxiv.org/html/1706.03762v7        # anchors and headings
uv run python -m lens ref-text "https://arxiv.org/html/1706.03762v7#S3.SS2.SSS1"   # the text of one section
uv run python -m lens ref-pdf https://example.org/paper.pdf "3.2 Byte Pair Encoding"   # pages of a PDF that hold a text
uv run python -m lens ref-pdf https://example.org/paper.pdf "3.2 Byte Pair Encoding" --chars 3000   # and the text of those pages
uv run python -m lens code-ls karpathy/nanoGPT '\.py$'                   # prints the commit, then the files
uv run python -m lens code-grep karpathy/nanoGPT model.py '^class ' --commit <hash>   # line numbers
uv run python -m lens code-grep karpathy/nanoGPT model.py . --commit <hash> --lines 29-76   # read those lines
```

Take the anchor and the heading from `ref-toc`, read the section with `ref-text`
before writing `covers`, and take commit and line numbers from `code-ls` and
`code-grep`. A PDF without section anchors is linked with `#page=N`.

### Writing a card

The reader knows how to program but has not studied machine learning.

Text:

- Simple English: short sentences, active voice, one term for one thing. No praise
  words, no history that the reader does not need.
- `summary`: one or two sentences that say what the concept is. At most 40 words.
- `body`: two to four paragraphs, 120 to 220 words. Start with the problem that the
  concept solves or with what it does, then how it works, then its limits or its
  relatives. Give one concrete example where one exists.
- `why`: one or two sentences on why the concept matters for models in use today.
- `formula`: only where a formula is the clearest statement. Plain text, one line
  each, with the symbols explained in the body or in brackets.
- Link another concept with `[[id]]` where it is first used in a text. Link only to
  ids that exist.
- A number or a result that is not common knowledge comes from a section that the
  card cites. Say whose result it is ("the authors report"). Name the model,
  the data set and the condition that the number belongs to, as the section does.
- A ranking ("most", "the standard", "the best-known", "every") needs a cited
  section that carries it. Without one, write "many", "a common", "a well-known".
- An example with concrete names or numbers comes from the source or is the
  card's own arithmetic, which a reader can redo from the text.
- The text is a paraphrase in the words of the library. Do not copy sentences from
  a paper.

References:

- At least one paper. The section is the place where the paper defines or shows the
  concept, not its abstract or its introduction, unless the concept is the subject
  of the introduction.
- Prefer the HTML page on arXiv, `https://arxiv.org/html/<id>#<anchor>`. It exists
  for most papers. For a paper that has no HTML page, link its PDF with `#page=N`.
- `authors`: up to three family names ("Press, Smith and Lewis"), otherwise
  "Vaswani et al.". `year`: the year of the first public version. A web page
  that is revised gets the year of the version that was read; a page without a
  date gets the year in which it was read. A name that the page does not print
  is not added from memory.
- `covers`: one or two sentences that say what this section shows, written after
  reading it with `ref-text`.
- Code is optional. Use it where a small, readable implementation exists, from the
  repository of the paper or a known teaching implementation. Read the lines with
  `--lines` first. `lines` covers the whole function or the statements that matter,
  `symbol` is a text inside them, `shows` says what the lines do.

A card does not change `title`, `aka`, `needs`, `order` or `exhibit` of its stub.

Place in the table of contents:

- `aka` holds another name of the concept that a cited source uses, or a method
  or tool that the card explains and cites ("BPE-dropout" on subword
  regularization, "Faiss" on approximate nearest-neighbour search). A wider
  topic, one use of the concept or a tool that the card only mentions is not an
  alias; it gets a card of its own or no entry.
- `needs` holds the concepts that the text of the card uses and that the reader
  must know first. A later development that the text only points to is a link,
  not a prerequisite. The reading order of a wing follows `needs`; `order` only
  decides among concepts that are equally ready.

### Checking

```bash
uv run python -m lens verify-library --offline     # structure only
uv run python -m lens verify-library               # structure, then every reference (needs internet)
uv run python -m lens verify-library attention     # the references of some concepts only
```

Fetched pages are kept under `.cache/refs` for 30 days (`--fresh` fetches again);
files at a pinned commit are kept for ever.

```bash
uv run python scripts/check_arxiv_fields.py agents inference   # the wings to check
```

compares the first author, the year and the start of the title of every arXiv
reference of the named wings with the arXiv listing (one request per 80 papers; it
waits and tries again when arXiv answers 429). The year may be up to two years after
the submission. References to other hosts are not covered.

## Technical Details

### What the checker proves

- Structure: ids, known wings and exhibits, prerequisites that exist and form no
  loop, links in the texts that resolve, complete references.
- Paper reference: the page loads and the heading at the anchor equals `section`
  exactly. For `#page=N` of a PDF: that page contains `section` (white space ignored).
- Code reference: the file at the pinned commit contains `symbol` within `lines`.

It does not look at `authors`, `year` and `paper`; `scripts/check_arxiv_fields.py`
does that for arXiv references. Neither proves that the explanation of a card is right. `covers` and `shows` say
what the source shows, so that a statement can be traced to it.

`ref-toc` prints, for every heading, an anchor that the checker resolves to that
heading: an id on the heading, or else the nearest id before it (the enclosing
section on arXiv pages).

### Reading order and the map

Inside a wing a concept comes after its prerequisites from the same wing; among
concepts that are ready at the same time, `order` and then the title decide. The
depth of a concept is 0 when it needs nothing from its wing, otherwise one more
than its deepest prerequisite there. The wing page draws one column per depth and a
line from every prerequisite to the concept that needs it.

### API

| Route | Returns |
|---|---|
| `GET api/library` | Wings with their concept ids in reading order, exhibits, and per concept: title, other names, wing, summary, status, prerequisites, exhibit, depth |
| `GET api/library/{id}` | One concept in full, the concepts that build on it, the links of its code references. 404 for an unknown id |
| `GET api/settings` | The host (device, GPU, model) and the providers without their keys |
| `PUT api/settings/providers/{id}` `{name, base_url, model?, api_key?}` | Creates or changes a provider. 422 with a sentence for an entry that cannot be stored |
| `DELETE api/settings/providers/{id}` | Removes a provider |
| `POST api/settings/providers/{id}/test` | `{ok, message}`: asks the provider for its list of models |

The library is read once at the start of the server.

### Pages

| Address | Page |
|---|---|
| `#/` | Library home: wings and exhibits |
| `#/wing/<wing>` | Map and reading order of one wing |
| `#/c/<concept>` | Card |
| `#/x` | List of exhibits |
| `#/x/lens/heads`, `lens`, `gen`, `visual` | The GPT-2 small exhibits |
| `#/x/tokenizer`, `attention`, `kvcache` | Smaller exhibits, see [exhibits.md](exhibits.md) |
| `#/settings` | Settings |

The model data is loaded and the first prompt is run when an exhibit page is opened
for the first time, not when the library is read.

### Remote providers

A provider is a name, the address of an OpenAI-compatible API, an optional default
model and an optional key, kept in `providers.json` in the data folder (mode 600).
The prompting exhibit uses a provider (see `documentation/reference/exhibits.md`);
all other exhibits run on this host.

The app has no sign-in. Two rules protect a stored key from the other users of the
app: it is never part of an answer to the browser, and it is dropped when the
address of its provider changes, so that nobody can make the server send it to
another address. Everybody who can open the app can still use a stored key through
an exhibit; see the decision record.
