import re


def accuracy(records):
    """Summary for the answer-matching benchmarks (math, gpqa, mmlu_pro, arc_challenge, mbpp, kk). accuracy_answered leaves
    out the responses no answer could be read from, which separates a wrong answer from one in the wrong form."""
    answered = [r for r in records if r["pred"] is not None]
    return {"accuracy": sum(r["correct"] for r in records) / len(records),
            "no_answer": len(records) - len(answered),
            "accuracy_answered": sum(r["correct"] for r in answered) / len(answered) if answered else 0.0}


def choice(response, letters):
    """The option letter a multiple-choice response settles on: the last "Answer: X" (the form the prompt asks for) or
    \\boxed{X}. A response with neither still counts when it says "the answer is X": small models often close that way,
    and it is no less clear. `letters` is a character range such as "A-E"."""
    text = response.replace("**", "")
    hits = (re.findall(rf"(?i)answer\s*:\s*\$?\(?([{letters}])(?![a-z])", text)
            or re.findall(rf"\\boxed\{{\(?([{letters}])\)?\}}", text)
            or re.findall(rf"(?i:answer\s+is)\s*:?\s*\$?(?:\\boxed\{{)?\(?([{letters}])(?![A-Za-z])", text))
    return hits[-1].upper() if hits else None
