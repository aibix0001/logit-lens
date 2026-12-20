"""Indirect-object-identification (IOI) prompts.

Templates are the ones listed in Appendix E, Figure 14 of Wang et al. 2022,
"Interpretability in the Wild" (arXiv 2211.00593v1). [A] is the indirect object
(IO), [B] the subject (S). The paper does not print its lists of names, places
and objects, so the lists below are ours; every entry is checked to be a single
GPT-2 token, as the paper requires.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from lens.model import LensModel

BABA_TEMPLATES = [
    "Then, [B] and [A] went to the [PLACE]. [B] gave a [OBJECT] to [A]",
    "Then, [B] and [A] had a lot of fun at the [PLACE]. [B] gave a [OBJECT] to [A]",
    "Then, [B] and [A] were working at the [PLACE]. [B] decided to give a [OBJECT] to [A]",
    "Then, [B] and [A] were thinking about going to the [PLACE]. [B] wanted to give a [OBJECT] to [A]",
    "Then, [B] and [A] had a long argument, and afterwards [B] said to [A]",
    "After [B] and [A] went to the [PLACE], [B] gave a [OBJECT] to [A]",
    "When [B] and [A] got a [OBJECT] at the [PLACE], [B] decided to give it to [A]",
    "When [B] and [A] got a [OBJECT] at the [PLACE], [B] decided to give the [OBJECT] to [A]",
    "While [B] and [A] were working at the [PLACE], [B] gave a [OBJECT] to [A]",
    "While [B] and [A] were commuting to the [PLACE], [B] gave a [OBJECT] to [A]",
    "After the lunch, [B] and [A] went to the [PLACE]. [B] gave a [OBJECT] to [A]",
    "Afterwards, [B] and [A] went to the [PLACE]. [B] gave a [OBJECT] to [A]",
    "Then, [B] and [A] had a long argument. Afterwards [B] said to [A]",
    "The [PLACE] [B] and [A] went to had a [OBJECT]. [B] gave it to [A]",
    "Friends [B] and [A] found a [OBJECT] at the [PLACE]. [B] gave it to [A]",
]

NAMES = [
    "Mary", "John", "Tom", "James", "Dan", "Sarah", "Paul", "Mark", "Anna", "David",
    "Michael", "Robert", "Laura", "Peter", "Kevin", "Emma", "Jack", "Alice", "George", "Lisa",
    "Adam", "Amy", "Brian", "Kate", "Steve", "Rachel", "Frank", "Jane", "Simon", "Ruth",
    "Henry", "Lucy", "Charlie", "Emily", "Martin", "Grace", "Ben", "Sam", "Max", "Rose",
]  # fmt: skip
PLACES = [
    "store", "park", "school", "office", "hospital", "garden", "restaurant", "station", "house", "shop",
    "library", "church", "beach", "farm", "hotel", "market", "museum", "bank", "zoo", "airport",
]  # fmt: skip
OBJECTS = [
    "drink", "ring", "book", "ball", "key", "apple", "computer", "letter", "gift", "bone",
    "phone", "pen", "watch", "card", "ticket", "flower", "map", "cake", "coin", "bag",
]  # fmt: skip

# Head roles as stated in the text of the paper (sections 3.1-3.4, appendices C, D, F, H, I).
PAPER_ROLES = {
    "name_mover": ["9.6", "9.9", "10.0"],
    "negative_name_mover": ["10.7", "11.10"],
    "s_inhibition": ["7.3", "7.9", "8.6", "8.10"],
    "induction": ["5.5", "6.9"],
    "duplicate_token": ["0.1", "3.0"],
    "previous_token": ["2.2", "4.11"],
}
# Named in the paper but outside the six classes this tool assigns.
PAPER_OTHER = {
    "backup_name_mover": ["9.0", "9.7", "10.1", "10.2", "10.6", "10.10", "11.2", "11.9"],
    "fuzzy_induction": ["5.8", "5.9"],
    "fuzzy_duplicate_token": ["0.10"],
}


def templates() -> list[str]:
    """BABA templates plus their ABBA forms (first [B] and [A] swapped)."""
    out = []
    for t in BABA_TEMPLATES:
        out.append(t)
        out.append(t.replace("[B] and [A]", "[A] and [B]", 1))
    return out


def single_tokens(model: LensModel, words: list[str]) -> list[str]:
    """Keep the words that are one token when preceded by a space."""
    tok = model.bridge.tokenizer
    return [w for w in words if len(tok.encode(" " + w, add_special_tokens=False)) == 1]


@dataclass
class IOIBatch:
    """Prompts from one template: equal length, same name positions."""

    template: str
    prompts: list[str]
    tokens: torch.Tensor  # (n, T) IOI prompts, start token first
    tokens_abc: torch.Tensor  # (n, T) same template with three unrelated names
    io: torch.Tensor  # (n,) token id of the indirect object
    s: torch.Tensor  # (n,) token id of the subject
    io_pos: int
    s1_pos: int
    s2_pos: int


def fill(template: str, a: str, b1: str, b2: str, place: str, obj: str) -> str:
    """Fill a template and cut the final indirect object, which the model must predict."""
    body, sep, tail = template.rpartition(" [A]")
    assert sep and tail == "", template
    first, second = body.split("[B]", 1)
    second_b = second.rsplit("[B]", 1)
    assert len(second_b) == 2, template
    text = first + b1 + second_b[0] + b2 + second_b[1]
    return text.replace("[A]", a).replace("[PLACE]", place).replace("[OBJECT]", obj)


def make_batches(model: LensModel, per_template: int, seed: int = 0) -> list[IOIBatch]:
    gen = torch.Generator().manual_seed(seed)
    names, places, objects = (single_tokens(model, w) for w in (NAMES, PLACES, OBJECTS))
    assert len(names) >= 5 and places and objects

    def pick(items: list[str], k: int) -> list[str]:
        return [items[i] for i in torch.randperm(len(items), generator=gen)[:k].tolist()]

    tok = model.bridge.tokenizer
    batches = []
    for template in templates():
        ioi, abc, io_ids, s_ids = [], [], [], []
        for _ in range(per_template):
            io, s, x, y, z = pick(names, 5)
            place, obj = pick(places, 1)[0], pick(objects, 1)[0]
            ioi.append(fill(template, io, s, s, place, obj))
            abc.append(fill(template, x, y, z, place, obj))
            io_ids.append(tok.encode(" " + io, add_special_tokens=False)[0])
            s_ids.append(tok.encode(" " + s, add_special_tokens=False)[0])
        tokens = model.bridge.to_tokens(ioi, prepend_bos=True)
        tokens_abc = model.bridge.to_tokens(abc, prepend_bos=True)
        assert tokens.shape == tokens_abc.shape, template
        first = tokens[0].tolist()
        s_positions = [i for i, t in enumerate(first) if t == s_ids[0]]
        io_positions = [i for i, t in enumerate(first) if t == io_ids[0]]
        assert len(s_positions) == 2 and len(io_positions) == 1, (template, ioi[0])
        io_t = torch.tensor(io_ids, device=tokens.device)
        s_t = torch.tensor(s_ids, device=tokens.device)
        # Same positions in every prompt of the template, and no padding.
        assert (tokens[:, io_positions[0]] == io_t).all() and (tokens[:, s_positions[1]] == s_t).all()
        batches.append(
            IOIBatch(template, ioi, tokens, tokens_abc, io_t, s_t, io_positions[0], s_positions[0], s_positions[1])
        )
    return batches
