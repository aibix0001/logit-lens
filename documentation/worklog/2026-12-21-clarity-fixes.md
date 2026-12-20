---
title: "Clarity fixes from the black-box test"
type: worklog
status: record
created: 2026-12-21
updated: 2026-12-21
related_issues: ["#5"]
related_mrs: ["!5"]
---

## What changed

Lens view (`frontend/src/lib/LensView.svelte`):

- Tabs reordered and relabelled: `Attention adds`, `MLP adds`, `Residual stream
  (running sum)`. The residual stream is still the default. The lens switch sits in
  one group with the tabs, next to the residual stream tab.
- Softmax of the residual stream has a row `all other tokens` (1 minus the sum of
  the top 10) with the number of tokens it covers and a hatched bar on the same
  scale.
- Layer outputs are shown as centred logits only. Softmax, log-softmax and raw
  logits are switched off there with a tooltip that gives the reason. The
  temperature slider has a tooltip when it is off. `fnPart` left the app state.
- Raw logits of the residual stream: one more sentence in the description, and no
  bars in "Final answer across layers".
- The logit lens description says that each row has its own normalisation scale.
- The last-layer row is marked "model output" and has a separator. The caption
  says that the rows below are read off with the lens.
- The selected cell is scrolled into view, the layer names stay in place during
  horizontal scroll, and the arrow keys move the selection (one tab stop).
- New row "Actual next token in the prompt" for every position but the last.

Heads view:

- The token strip scrolls the selected position into view.
- The user's head selection stays across prompts (`headAuto` in the app state).
  While the app selects the head, the scores panel states the rule.
- A share below half a percent reads `<1%`, not `0%` (`pct` in `format.ts`); the
  heatmap tooltip and the lens view use `<0.1%` (`pct1`).
- The source list says "top 8 of N" when it is cut.
- The "?" of the source panel opens "Attention pattern".

Shell (`frontend/src/App.svelte`):

- When the results on screen do not belong to the text in the prompt field (after
  an error, during a run, while the field is edited), the results are dimmed and a
  line names the prompt they belong to.
- The token limit from `api/meta` stands next to the prompt field.

Backend (`lens/payload.py`): lens blocks carry `next`, the centred logit of the
token that follows in the prompt. No existing number changed.

## Why

A black-box test of the running app listed these points. Most were texts and
controls that let a reader draw a wrong conclusion from correct numbers: a
probability for a single component, raw logits compared between layers, residual
stream rows read as if they were on one scale, results of an earlier prompt under
a new prompt text.

## How

- Two inferences of the test were confirmed in the code before any text was
  written. `LensModel.decode` computes the final norm's scale from each layer's
  state, and the layer outputs use `final_scale` of the real pass. `run()` in
  `state.svelte.ts` selected the head with the largest absolute direct logit effect
  at the last position on every new prompt.
- The disabled function buttons use `aria-disabled`, not `disabled`, so that the
  tooltip with the reason works in every browser.
- `reveal()` in `format.ts` scrolls only the horizontal scroller, so a run never
  moves the page, and it leaves room for the sticky label column.
- The remaining mass is clamped at 0: at temperature 0.25 the rounded top 10 can
  sum to 1.0002.

Checks: `uv run pytest` 44 passed. Headless Firefox on the test prompt: `all other
tokens` reads 7.4% at T=1, 58.2% at T=1.5, 99.7% at T=5 and `<0.1%` at T=0.25; the
reference values of the test (top-10 mass per temperature, both lenses equal at
the last layer, attention rows) were read back from the API unchanged.

Left for the owner:

- The "?" next to the "Heads" title has no concept entry that describes the
  automatic classification. Add an entry or remove the button.
- A caption that compares the classes with the IOI paper, and a note on head
  10.10 (backup name mover in the paper). The name-mover and S-inhibition scores
  are measured on IOI prompts, so "general behaviour" is not true for all classes.
- The embeddings as one more component. Confirmed in the code: attention and MLP
  pushes miss the token and position embeddings and the constant from the final
  norm bias and the unembedding bias
  (`test_component_logit_effects_sum_to_final_logits`). The embedding has one row,
  not one per layer, so its place in the view is a design decision.
- Tokens that are partial characters shown as escaped bytes.
