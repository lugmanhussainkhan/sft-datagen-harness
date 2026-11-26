"""ARC-Challenge (1,172 questions): zero-shot CoT in the GPQA format. Numeric option labels (1-4) are mapped to letters
in the data file; 4 questions have 3 options and 3 have 5."""

import re

from . import accuracy

REQUEST = {"max_tokens": 2048}
RUNS = 3
METRIC = "accuracy"
summarize = accuracy
PROMPT = """Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of {letters}. Think step by step before answering.

{question}

{options}"""


def prompt(item):
    letters = "ABCDE"[: len(item["options"])]
    return PROMPT.format(letters=letters, question=item["question"],
                         options="\n".join(f"{l}) {o}" for l, o in zip(letters, item["options"])))


def score(item, response):
    text = response.replace("**", "")
    hits = re.findall(r"(?i)answer\s*:\s*\$?\(?([A-E])(?![a-z])", text) or re.findall(r"\\boxed\{\(?([A-E])\)?\}", text)
    pred = hits[-1].upper() if hits else None
    return {"pred": pred, "correct": pred == item["answer"]}
