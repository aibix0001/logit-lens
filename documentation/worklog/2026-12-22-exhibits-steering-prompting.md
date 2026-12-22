---
title: "Exhibits: steering, prompting on a remote model"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#20"]
related_mrs: ["!18"]
---

## What changed

- Two exhibits with module, route, page and library entry: `steering` and
  `prompting` (see `documentation/reference/exhibits.md`).
- `providers.chat`: one chat completion on a stored provider. `prompting` is the
  first exhibit that runs on a remote provider; the settings page says so.
- `steering-vector` and `representation-engineering` point to the steering exhibit.
  The concepts of the prompting wing get their link when their cards are merged
  (#19).

## Why

Step 4 of #12. The request for the library asked to keep the way open for remote
providers where the host cannot run an experiment; a model that follows
instructions is such a case.

## How

- Steering uses the bridge hook `hook_resid_pre`. The first try built the direction
  from the single words "Love" and "Hate": its length was 47 against 61 for a
  residual vector, and whole-number strengths destroyed the text. Sentences as
  contrast texts give a direction of length 25 against 108 at layer 8, and strength
  2 changes the topic without breaking the text.
- The prompting page sends nothing when it opens, because a call can cost money.
- Tests use a provider on 127.0.0.1 that records what it receives. No real key and
  no real provider was used; the path to a real provider is not tested.

## Checks

- `uv run pytest`: 137 passed (9 new: strength zero changes nothing, the steering
  result and its sweep, the chat request and the answer fields, provider errors as
  messages, the three prompt forms, the match on the final answer, the route
  against a local provider with the key in the header and not in the answer,
  refusals).
- `npm run check`: 0 errors, 0 warnings.
- Headless Firefox: steering shows three continuations, the sweep chart and the
  reading of the direction; prompting shows its note without a provider, then, with
  a stand-in provider on 127.0.0.1 stored through the settings API, the three
  answers, token counts and the prompts as sent; the key is not in the page; no
  sideways scrolling at 420 px; no console messages. The stand-in was removed
  afterwards.

## Measured on this host

Default steering (layer 8, strength 2, prompt "I think that you are"): without the
addition the model writes "right. I think that you are right."; with it "very happy
with your purchase. I have been looking for a great gift for my wife"; with the
opposite "going to have to do something." The direction read through the
unembedding pushes up "Excellent", "gifts", "complimentary" and pushes down
"Worse", "inflicted", "insults".
