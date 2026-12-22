"""Tokenizer exhibit: a text as GPT-2 tokens, and the byte-pair merges that build them.

The merges are replayed here from the tokenizer's own merge list, so that every step
can be shown. The result is compared with what the tokenizer returns.
"""

from __future__ import annotations

import json

MAX_CHARS = 500


def byte_chars() -> dict[int, str]:
    """The character that stands for each byte in the GPT-2 vocabulary files.

    Printable bytes stand for themselves; the others (the space among them) are moved
    to code points from 256 up, so that no symbol is white space or a control
    character. The same table as `bytes_to_unicode` in openai/gpt-2, src/encoder.py.
    """
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    chars = {b: chr(b) for b in printable}
    moved = 0
    for b in range(256):
        if b not in chars:
            chars[b] = chr(256 + moved)
            moved += 1
    return chars


CHAR_BYTE = {c: b for b, c in byte_chars().items()}


def piece(symbol: str, vocab: dict[str, int] | None = None) -> dict:
    """A symbol of the vocabulary as bytes, and as text when the bytes are complete UTF-8."""
    raw = bytes(CHAR_BYTE[c] for c in symbol)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    out = {"bytes": list(raw), "text": text}
    if vocab is not None:
        out["id"] = vocab[symbol]
    return out


def merge_steps(symbols: list[str], ranks: dict[tuple[str, str], int]) -> list[dict]:
    """Byte-pair encoding of one word. Each step joins the pair that was learned first.

    Returns one entry per step: the rank of the merge, the pair, and the symbols after it.
    """
    steps = []
    while len(symbols) > 1:
        best = min(zip(symbols, symbols[1:]), key=lambda pair: ranks.get(pair, len(ranks)))
        if best not in ranks:
            break
        merged, i = [], 0
        while i < len(symbols):
            if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == best:
                merged.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        symbols = merged
        steps.append({"rank": ranks[best], "pair": list(best), "symbols": list(symbols)})
    return steps


class Bpe:
    """The merge list and the vocabulary of a Hugging Face byte-level BPE tokenizer."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        model = json.loads(tokenizer.backend_tokenizer.to_str())["model"]
        if model["type"] != "BPE":
            raise ValueError(f"the tokenizer exhibit needs a BPE tokenizer, not {model['type']}")
        pairs = [tuple(m) if isinstance(m, list) else tuple(m.split(" ")) for m in model["merges"]]
        self.ranks: dict[tuple[str, str], int] = {pair: rank for rank, pair in enumerate(pairs)}
        self.vocab: dict[str, int] = model["vocab"]

    def explain(self, text: str) -> dict:
        words, ids = [], []
        for symbol_text, (start, end) in self.tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str(text):
            symbols = list(symbol_text)
            steps = merge_steps(symbols, self.ranks)
            final = steps[-1]["symbols"] if steps else symbols
            ids += [self.vocab[s] for s in final]
            words.append(
                {
                    "start": start,
                    "end": end,
                    "symbols": [piece(s) for s in symbols],
                    "steps": [
                        {
                            "rank": step["rank"],
                            "pair": [piece(s) for s in step["pair"]],
                            "symbols": [piece(s) for s in step["symbols"]],
                        }
                        for step in steps
                    ],
                    "pieces": [piece(s, self.vocab) for s in final],
                }
            )
        return {
            "chars": len(text),
            "bytes": len(text.encode("utf-8")),
            "tokens": len(ids),
            "merges": len(self.ranks),
            "vocab": len(self.vocab),
            "words": words,
            # the tokenizer's own result for the same text
            "agrees": ids == self.tokenizer(text, add_special_tokens=False).input_ids,
        }
