"""Compare the automatic head classes with the roles stated in the IOI paper."""

from __future__ import annotations

from lens.ioi import PAPER_OTHER, PAPER_ROLES

SCORE_OF_CLASS = {
    "name_mover": "logit_diff_direct",
    "negative_name_mover": "logit_diff_direct",
    "s_inhibition": "s_inhibition_patch",
    "induction": "prefix_matching",
    "duplicate_token": "duplicate_token_attention",
    "previous_token": "prev_token_attention",
}


def _key(name: str) -> tuple[int, int]:
    layer, head = name.split(".")
    return int(layer), int(head)


def ioi_report(data: dict, table: list[list[dict]], thresholds: dict) -> str:
    ours: dict[str, list[str]] = {name: [] for name in PAPER_ROLES}
    for layer, row in enumerate(table):
        for head, entry in enumerate(row):
            if entry["class"]:
                ours[entry["class"]].append(f"{layer}.{head}")
    paper_other = {h: role for role, heads in PAPER_OTHER.items() for h in heads}

    def score(head: str, name: str) -> str:
        layer, h = _key(head)
        return f"{table[layer][h]['scores'][name]:+.3f}"

    stats = data["ioi"]
    lines = [
        f"IOI prompts: {stats['prompts']}, mean logit difference {stats['mean_logit_diff']:.2f}, "
        f"indirect object preferred in {stats['io_over_s_rate']:.1%} of prompts.",
        "Name movers used as receivers for path patching: "
        + ", ".join(f"{layer}.{head}" for layer, head in data["receivers"])
        + ".",
        "",
        "| Class | Paper | Lens | Same | Only in paper | Only in Lens (score; paper's role if any) |",
        "|---|---|---|---|---|---|",
    ]
    for name, paper in PAPER_ROLES.items():
        mine = ours[name]
        col = SCORE_OF_CLASS[name]
        same = sorted(set(paper) & set(mine), key=_key)
        missing = sorted(set(paper) - set(mine), key=_key)
        extra = sorted(set(mine) - set(paper), key=_key)
        lines.append(
            f"| {name} | {', '.join(paper)} | {', '.join(mine) or '-'} | {', '.join(same) or '-'} | "
            + (", ".join(f"{h} ({score(h, col)})" for h in missing) or "-")
            + " | "
            + (", ".join(f"{h} ({score(h, col)}; {paper_other.get(h, 'not named')})" for h in extra) or "-")
            + " |"
        )
    return "\n".join(lines)
