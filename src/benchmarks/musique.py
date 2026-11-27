"""MuSiQue-Ans (2,417 dev questions, 2-4 hops): the question with its 17-20 paragraphs in context (2-4 of them support
the answer, the rest are distractors), zero-shot CoT, last line 'Answer: ...'. Scored as in the official MuSiQue
evaluation: SQuAD-normalized exact match and token F1, each the max over the answer and its aliases. `correct` is exact
match (so --train keeps only exact answers); the reported metric is F1. No 'Answer:' line means no answer.
"""

import re
import string
from collections import Counter

REQUEST = {"max_tokens": 2048}
RUNS = 3
METRIC = "f1"
PROMPT = """Answer the question below using the paragraphs that follow. The answer takes several steps: each step needs a fact from a different paragraph, and later steps build on earlier ones. Think step by step. The last line of your response should be of the following format: 'Answer: $ANSWER' (without quotes) where ANSWER is just the final answer as a short phrase (a name, date, number or other short span), not a sentence.

{paragraphs}

Question: {question}"""


def prompt(item):
    paragraphs = "\n\n".join(f"Paragraph {i}: {p['title']}\n{p['text']}" for i, p in enumerate(item["paragraphs"], 1))
    return PROMPT.format(paragraphs=paragraphs, question=item["question"])


def normalize(s):
    """SQuAD answer normalization: lowercase, drop punctuation and articles, collapse whitespace."""
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def extract(response):
    text = response.replace("**", "")
    hits = re.findall(r"(?im)^.*?\banswer\s*:\s*(.+?)\s*$", text) or re.findall(r"\\boxed\{([^{}]+)\}", text)
    if not hits:
        return None
    pred = re.sub(r"^\\text\{(.*)\}$", r"\1", hits[-1].strip().strip("$").strip())
    return pred.strip().strip("\"'`").rstrip(".").strip() or None


def score(item, response):
    pred = extract(response)
    golds = [item["answer"], *item["answer_aliases"]]
    if pred is None:
        return {"pred": None, "correct": False, "f1": 0.0}
    return {"pred": pred, "correct": any(normalize(pred) == normalize(g) for g in golds),
            "f1": max(f1(pred, g) for g in golds)}


def summarize(records):
    by_hops = {}
    for r in records:
        by_hops.setdefault(int(r["id"][0]), []).append(r["f1"])
    n = len(records)
    return {"f1": sum(r["f1"] for r in records) / n, "em": sum(r["correct"] for r in records) / n,
            "no_answer": sum(r["pred"] is None for r in records),
            "by_hops": {h: sum(v) / len(v) for h, v in sorted(by_hops.items())}}
