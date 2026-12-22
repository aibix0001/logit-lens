---
title: "ADR: library content as TOML files, provider keys on the server"
type: decision
status: accepted
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#13"]
related_mrs: ["!12"]
---

## Context

Lens grows into a library of about 400 concepts with checked references (#12).
The content needs a form that many cards can be written in, that a program can
check, and that the server can read without a build step. Experiments that do not
fit the host shall be able to run at a remote provider, which needs a key. The app
has no sign-in and is reachable from the whole lab network.

## Decision

1. One TOML file per concept with fixed fields, not Markdown. The fields can be
   checked one by one, the front end needs no Markdown renderer, and Python reads
   TOML without a dependency. Texts allow two marks only: a link to another card and
   code.
2. A reference is data that a program checks against its source: the heading at an
   anchor for a paper, a symbol at lines of a pinned commit for code.
3. Provider keys are stored on the server, in the data folder. They are never sent
   back to the browser, and a key is dropped when the address of its provider changes.

## Consequences

- A card cannot hold tables, pictures or typeset formulas. Formulas are plain text
  lines. A richer card needs a new field and a new check.
- The check covers the references, not the truth of the explanation texts.
- A stored key works from every device, but everybody who can open the app can
  spend it through an exhibit and can change the settings. The alternative, a key
  kept in each browser, would limit its use to the person who has it, at the price
  of entering it on every device. The owner can ask for that change; it touches the
  store and the settings page only.
- The server makes requests to an address a user entered. This is acceptable only
  on a network of trusted users.
