"""Build data/musique_train.jsonl (19,938 questions) and data/musique_test.jsonl (2,417, the dev set: the official test
set has no public answers) from MuSiQue-Ans v1.0. The train file is ~200 MB, so neither is shipped in data/:

    uv run src/prepare_musique.py

Each item keeps the question, its 17-20 paragraphs (in the dataset's order, supporting ones flagged), the answer and its
aliases, and the gold decomposition. `solution` is built from that decomposition: one line per hop (the sub-question
with earlier hops' answers filled in, its answer and the paragraph it comes from), then "Answer: <answer>".
"""

import json
import re
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO, REVISION = "dgslibisey/MuSiQue", "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"  # mirror of the v1.0 release files
SPLITS = {"train": "musique_ans_v1.0_train.jsonl", "test": "musique_ans_v1.0_dev.jsonl"}


def hop_text(question, answers):
    """A sub-question with #k replaced by hop k's answer; "subject >> relation" (Wikidata hops) becomes "subject, relation"."""
    # only earlier hops: "#9 Dream" (a song) is a title, not a reference
    q = re.sub(r"#(\d+)", lambda m: answers[int(m.group(1)) - 1] if int(m.group(1)) <= len(answers) else m.group(0),
               question).strip()
    subject, sep, relation = q.partition(">>")
    return f"{subject.strip()}, {relation.strip()}" if sep else q


def solution(row):
    answers, lines = [], []
    for hop in row["question_decomposition"]:
        p = hop["paragraph_support_idx"]
        lines.append(f'Paragraph {p + 1} ("{row["paragraphs"][p]["title"]}"): '
                     f'{hop_text(hop["question"], answers)} -> {hop["answer"].strip().rstrip(",")}')
        answers.append(hop["answer"].strip().rstrip(","))
    return "\n".join(lines) + f"\n\nAnswer: {row['answer']}"


for split, fname in SPLITS.items():
    path = hf_hub_download(REPO, fname, repo_type="dataset", revision=REVISION)
    out = Path(__file__).resolve().parents[1] / f"data/musique_{split}.jsonl"
    with open(path) as f, open(out, "w") as fo:
        for line in f:
            row = json.loads(line)
            assert [p["idx"] for p in row["paragraphs"]] == list(range(len(row["paragraphs"])))
            fo.write(json.dumps({
                "id": row["id"], "question": row["question"].strip(), "answer": row["answer"],
                "answer_aliases": row["answer_aliases"],
                "paragraphs": [{"title": p["title"], "text": p["paragraph_text"], "supporting": p["is_supporting"]}
                               for p in row["paragraphs"]],
                "decomposition": [{"question": h["question"], "answer": h["answer"], "paragraph": h["paragraph_support_idx"]}
                                  for h in row["question_decomposition"]],
                "solution": solution(row)}, ensure_ascii=False) + "\n")
    print(f"wrote {out}")
