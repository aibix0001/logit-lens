---
title: "Head classification and the IOI reproduction"
type: reference
status: active
created: 2026-12-20
updated: 2026-12-20
related_issues: ["#1"]
related_mrs: ["!1"]
---

## Overview

Every head gets scores from real forward passes on synthetic prompts. A head gets a
class when it meets every bound of that class in `config/thresholds.toml`; otherwise
it stays unclassified. The UI shows all scores of the selected head and marks the
bounds it met. Scores are cached in `.cache/head_scores.json` and measured again
when the model, the parameters or the set of scores change.

## Usage

```bash
uv run python -m lens classify      # measure again and print classified heads with scores
uv run python -m lens ioi-report    # table: IOI paper against Lens
```

## Configuration

`config/thresholds.toml`: `order` (first matching class wins), one table of bounds
per class (`<score>_min`, `<score>_max`), and display thresholds. A changed
threshold takes effect at the next server start without a new measurement. The
exception is a name-mover bound that changes the set of name movers: path
patching depends on that set, so the scores are measured again.

| Class | Bounds |
|---|---|
| Name mover | attention to IO ≥ 0.25 and direct push on IO − S ≥ 0.4 logits |
| Negative name mover | attention to IO ≥ 0.25 and direct push on IO − S ≤ −0.4 logits |
| S-inhibition | path patching into name movers ≤ −0.02 (the paper's 2 % effect size) |
| Induction | prefix matching ≥ 0.5 and copying ≥ 0.1 logits |
| Duplicate token | duplicate-token attention ≥ 0.1 |
| Previous token | previous-token attention ≥ 0.4 |

The thresholds were set so that every head the IOI paper names for a class gets
that class. They are a choice, not a measurement.

## Technical Details

### Scores

Random-token prompts: 16 sequences of 100 random tokens, repeated twice, with a
start token (as in the IOI paper, appendices H and I).

| Score | Measured as |
|---|---|
| Previous-token attention | mean attention from a token to the token before it |
| Duplicate-token attention | mean attention from a token in the second half to its earlier copy |
| Prefix matching | mean attention from a token in the second half to the token after its earlier copy |
| Copying | mean direct logit push on the correct next token in the second half |

IOI prompts: the paper's 15 templates (appendix E) in both name orders, 8 prompts
each, 240 in total, measured at the last position.

| Score | Measured as |
|---|---|
| Attention to IO / S / S2 | mean attention to the indirect object, both subject tokens, the second subject token |
| Direct push on IO − S | mean direct effect on logit(IO) − logit(S) |
| Path patching into name movers | relative change of the logit difference when only this head's output, taken from prompts with three unrelated names, reaches the name movers' queries |

Path patching follows appendix B of the paper: all heads are frozen to their values
from the clean run, the sender head comes from the other run, MLPs are recomputed,
the queries of the receiver heads are recorded, and a last run patches only these
queries. The receivers are the heads that meet the name-mover bounds.

On the 240 prompts the model has a mean logit difference of 3.43 and prefers the
indirect object in 98.8 % of prompts.

### Reproduction of the IOI paper's head roles

Paper: Wang et al., "Interpretability in the Wild", arXiv 2211.00593v1. Result of
`python -m lens ioi-report` on 2026-12-20:

| Class | Paper | Lens | Only in Lens |
|---|---|---|---|
| Name mover | 9.6, 9.9, 10.0 | 9.6, 9.9, 10.0, 10.10 | 10.10 (+0.47) |
| Negative name mover | 10.7, 11.10 | 10.7, 11.10 | |
| S-inhibition | 7.3, 7.9, 8.6, 8.10 | 7.3, 7.9, 8.6, 8.10 | |
| Induction | 5.5, 6.9 | 5.1, 5.5, 6.9, 7.2, 7.10 | 5.1, 7.2, 7.10 |
| Duplicate token | 0.1, 3.0 | 0.1, 0.5, 3.0 | 0.5 |
| Previous token | 2.2, 4.11 | 2.2, 3.2, 3.7, 4.11, 5.6, 6.8 | 3.2, 3.7, 5.6, 6.8 |

Every head the paper names is found with the paper's class. No paper head is
missing. The differences are extra heads:

- **10.10 as a name mover.** The paper lists 10.10 as a backup name mover. Its
  direct push here (+0.47 logits) is almost the same as 10.0's (+0.49), so no
  threshold on this score separates them. The paper separates them by what happens
  when the name movers are knocked out, which Lens does not measure. Backup name
  movers are not a class in Lens.
- **Extra induction, duplicate-token and previous-token heads.** The paper names
  the heads that take part in the IOI circuit. Lens classifies by general behaviour
  on random tokens, so heads with the same behaviour outside the circuit also get
  the class. Example: 0.5 has a higher duplicate-token score (0.71) than 0.1 (0.15).
  The paper's "fuzzy" induction heads 5.8 and 5.9 and fuzzy duplicate-token head
  0.10 stay unclassified.
- **S-inhibition margin.** The four paper heads score −0.18 (8.6), −0.13 (8.10),
  −0.11 (7.9) and −0.06 (7.3). The next heads are 9.7 (−0.019) and 8.3 (−0.012),
  just under the 2 % bound.

### Limits

- The copying score is a direct logit push. The Induction Heads paper defines its
  copying score differently (on the OV circuit); that definition is not implemented.
- The name, place and object lists in `lens/ioi.py` are our own single-token words.
  The templates are the paper's.
- Classes describe behaviour on these synthetic prompts. On another prompt a head
  can do something else; the views always show the real pass for the prompt.
