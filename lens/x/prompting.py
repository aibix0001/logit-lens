"""Prompting exhibit: one question in three prompt forms, answered by a model of a remote provider."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from lens import providers

MAX_QUESTION_CHARS = 1000
MAX_TOKENS = 500  # limit of the answer, the same for every form

# Worked examples for the few-shot form. They are part of the exhibit, not of any data set.
EXAMPLES = [
    ("A shelf holds 4 rows of 9 books. 7 books are lent out. How many books are on the shelf?", "29"),
    ("A train leaves at 14:40 and arrives at 17:05. How many minutes does the trip take?", "145"),
    ("Tom is twice as old as Ana. In 6 years they will be 42 years old together. How old is Ana now?", "10"),
]
ANSWER_ONLY = "Give only the final answer, without an explanation."
STEP_BY_STEP = "Think step by step. Then give the final answer on a last line that starts with 'Answer:'."


def forms(question: str) -> list[dict]:
    """The three prompts for a question, as the messages that are sent."""
    shots = []
    for q, a in EXAMPLES:
        shots += [{"role": "user", "content": f"{q}\n{ANSWER_ONLY}"}, {"role": "assistant", "content": a}]
    return [
        {
            "id": "zero-shot",
            "title": "Zero-shot",
            "concept": "zero-shot-prompting",
            "what": "The question alone.",
            "messages": [{"role": "user", "content": f"{question}\n{ANSWER_ONLY}"}],
        },
        {
            "id": "few-shot",
            "title": "Few-shot",
            "concept": "few-shot-prompting",
            "what": f"{len(EXAMPLES)} solved examples come first, as earlier turns of the conversation.",
            "messages": shots + [{"role": "user", "content": f"{question}\n{ANSWER_ONLY}"}],
        },
        {
            "id": "chain-of-thought",
            "title": "Chain of thought",
            "concept": "chain-of-thought",
            "what": "The model is asked to reason before it answers.",
            "messages": [{"role": "user", "content": f"{question}\n{STEP_BY_STEP}"}],
        },
    ]


def final_answer(text: str) -> str:
    """The part of an answer that counts: what follows the last 'Answer:', or the whole text."""
    marker = text.rfind("Answer:")
    return (text[marker + len("Answer:") :] if marker >= 0 else text).strip()


def ask(provider: dict, question: str, expected: str, chat=providers.chat) -> list[dict]:
    """Send the three forms at the same time and return them with their answers."""
    expected = expected.strip()

    def one(form: dict) -> dict:
        try:
            reply = chat(provider, form["messages"], MAX_TOKENS)
        except providers.ChatError as exc:
            return {**form, "error": str(exc)}
        # a plain text match in the final answer; it can be fooled, and the page says so
        match = expected.casefold() in final_answer(reply["text"]).casefold() if expected else None
        return {**form, "error": "", **reply, "matches": match}

    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(one, forms(question)))
