# sft-data-generation

Benchmarks and SFT-data generation for studying how the source of training data affects learning and forgetting.
Models are called through [LiteLLM](https://docs.litellm.ai/docs/providers), so any vLLM server or hosted provider works.

```
data/              <bench>_<split>.jsonl
src/benchmarks/    one module per benchmark: prompt(), score(), summarize()
src/evaluate.py
src/self_rewrite.py
src/teacher_feedback.py
src/kk_guides.py
src/guided_generation.py
src/prepare_gpqa.py
src/prepare_musique.py
```

## Setup

```bash
uv sync
HF_TOKEN=... uv run src/prepare_gpqa.py   # GPQA is gated: accept its terms on the Hub first
uv run src/prepare_musique.py             # MuSiQue train is ~200 MB, so it is built rather than shipped
```

For a vLLM server, either pass `api_base` in `--model-args` or `export HOSTED_VLLM_API_BASE=http://localhost:8000/v1`.

## Evaluate

```bash
uv run src/evaluate.py --model hosted_vllm/Qwen/Qwen2.5-3B-Instruct --model-args '{"temperature": 0.1}'
uv run src/evaluate.py --bench math gpqa --model hosted_vllm/Qwen/Qwen2.5-3B-Instruct
```

| Bench | Items | Runs | Metric |
|---|---|---|---|
| `ifeval` | 541 | 3 | prompt-level strict accuracy |
| `ifbench` | 300 | 3 | prompt-level strict accuracy |
| `math` (MATH levels 3–5) | 1,024 | 3 | accuracy |
| `gpqa` (Diamond) | 198 | 3 | accuracy |
| `mmlu_pro` (5-shot) | 12,032 | 3 | accuracy |
| `kk` (Knights and Knaves, 2–8 people) | 700 | 3 | accuracy (every identity right; `by_people` in the summary) |
| `arc_challenge` | 1,172 | 3 | accuracy |
| `mbpp` (full) | 500 | 3 | pass@1 (accuracy: the three test asserts pass) |
| `musique` (MuSiQue-Ans dev, 2–4 hops) | 2,417 | 3 | answer F1 (`em` and `by_hops` in the summary) |

`--bench` defaults to all but `ifbench`, `gpqa` and `mmlu_pro`, which run only when named (`--bench ifbench gpqa mmlu_pro`). `--model-args` is passed to `litellm.completion` and overrides the bench defaults
(e.g. `max_tokens`). No seed is sent, so runs differ by sampling alone. Every request of every selected bench and run
goes through one pool of `--concurrency` threads, so runs overlap: the next run's requests start while the previous run's last ones finish.

A request that passes the 600 s timeout is recorded as unanswered (`finish_reason: "timeout"`, `timed_out` in the summary)
and not sent again, because a second sample would quietly replace an answer that ran too long. Connection and server
errors are retried. `kk` is limited to 4,096 tokens: 2 of 25,200 saved responses were correct and longer, and a higher limit
mostly lets repetition loops run until the timeout.

Answers are read leniently where the form does not change the content. `arc_challenge` and `gpqa` take the last
`Answer: X` or `\boxed{X}`, and otherwise the last "the answer is X". `math` needs `\boxed{}`. The summaries of the
answer-matching benches give `no_answer` and `accuracy_answered` (accuracy over the responses an answer was read from)
next to `accuracy`, so a wrong answer can be told from one in the wrong form.

`mbpp` runs the model's code on this machine: the last ```` ```python ```` block (or, with no block, the whole response
when all of it is Python), with the test setup code and the three
asserts, in a fresh `python -I` process (temp working dir, 10 s limit, destructive `os`/`shutil`/`subprocess` functions
disabled). That guard stops accidents, not malicious code, so evaluate untrusted models somewhere disposable. The
reference solutions of 3 test problems (ids 180, 367, 493) fail their own tests; they are kept, as in the original set.

`musique` puts the question's 17–20 paragraphs (2–4 supporting, the rest distractors) in the prompt and asks for a
final `Answer:` line. F1 and exact match are SQuAD-normalized and taken over the answer and its aliases, as in the
official evaluation. `correct` is exact match, so `--train` keeps only responses with an exact answer.

```
runs/<model>/report.json                 mean of each bench's metric over its runs
runs/<model>/<bench>/r<k>.jsonl          scored records, appended as answers arrive
runs/<model>/<bench>/r<k>.summary.json
```

Finished runs are skipped and interrupted ones resume. `--force` redoes the selected benches, `--limit N` writes to
`runs/<model>_limitN/`. Each invocation ends with a table of every model under `runs/`.

`--rescore` sends no requests: it scores a model's saved responses again with the current rules and rewrites its
summaries and report, keeping the request settings recorded when it ran.

```bash
uv run src/evaluate.py --rescore --root <results folder> --name <model folder>
```

## Train-set generation

```bash
uv run src/evaluate.py --train --bench kk math --sample 1000 --runs 4 --model <strong model>
```

`--train` runs the same harness (prompt, request defaults, scoring) on `data/<bench>_train.jsonl` and writes to
`outputs/train/<model>[_sample<N>]/`. Benches without a train split are skipped. `--runs` is the maximum number of tries
per item: try *k* + 1 goes only to items whose tries so far gave no correct, non-empty, untruncated response, and it is
queued as soon as try *k* comes back, in the same pool as everything else. Try *k* is written to
`r<k>.jsonl`; interrupted runs resume, and rerunning with a larger `--runs` gives unsolved items more tries. Each bench
gets `summary.json` (solve rate, the try that solved each item, requests), `sft.jsonl` (per solved item, its accepted
response paired with the eval prompt) and `sft_gold.jsonl` (the gold solutions for the same items). `--all-runs` sends
every run to every item instead. `--sample N` picks the same items as `self_rewrite.py --sample N`.

## Self-rewrite

```bash
uv run src/self_rewrite.py --bench math --model hosted_vllm/Qwen/Qwen2.5-3B-Instruct --sample 1000
uv run src/self_rewrite.py --bench kk --model hosted_vllm/Qwen/Qwen2.5-3B-Instruct --sample 1000
```

The model is shown the question and its reference solution and writes its own solution. Each item gets up to 4
attempts (`--max-trials`); one is kept if it is not empty, not truncated, correct, and does not mention the reference.
Attempt *t* goes only to items no earlier attempt accepted, and is queued as soon as attempt *t* - 1 comes back, so
attempts overlap in one pool. Output goes to `outputs/self_rewrite/<bench>_<model>/`:

```
attempt<t>.jsonl     one scored record per item sent in attempt t, appended as each response arrives
rewrites.jsonl       every item with its accepted response and all its attempts
sft.jsonl            accepted rewrites as user/assistant pairs with the eval prompt
sft_gold.jsonl       gold solutions for the same items
summary.json
```

A stopped run loses nothing: rerun the same command and it resumes from the attempt files. The last four files are
rebuilt from the attempt files at the end of every run. `--force` starts over.

## Teacher feedback

```bash
uv run src/teacher_feedback.py --bench math --sample 1000 \
    --student hosted_vllm/Qwen/Qwen2.5-3B-Instruct --teacher anthropic/claude-haiku-5-5
```

The student answers, a teacher writes a step-by-step review of everything wrong with the attempt without giving the
answer away, and the student writes a new full solution with that attempt and the review in front of it. There is one
round per item. The teacher writes no solution tokens, so every accepted answer comes from the student.

- **First answers** come from `evaluate.py --train`'s `r0.jsonl` for the same student, `--sample` and `--limit` when that
  file exists (`--initial` points elsewhere). Only the items it lacks are generated. The items are those of
  `data/<bench>_train.jsonl`, drawn the same way as `evaluate.py --train --sample N`.
- **Accepted** means not empty, not truncated and correct. A revision also must not mention the earlier attempt or the
  review.
- **The teacher** reviews wrong, unanswered and truncated first answers (empty ones get no review). It sees the problem,
  the reference solution, the attempt and what is wrong with it, and lists every mistake in order, each with where it
  is and why it is wrong. A review that states the answer in the bench's answer format (`\boxed{}`, or a full kk
  CONCLUSION) is sent back to be rewritten, up to 3 tries.
- **The student** gets one user message: the eval prompt, then `--- Your attempt ---` and `--- Teacher's review ---`. If
  the request is rejected (usually because it no longer fits the context window), the item has no revision.

Output goes to `outputs/teacher_feedback/<bench>_<student>_by_<teacher>/`:

```
first.jsonl          every first answer and its score
feedback.jsonl       every teacher try (review, whether it reveals the answer)
revised.jsonl        every revision and its score
dialogues.jsonl      every item with its accepted response, accepted_from (first/revised), first answer, reviews, revision
sft.jsonl            accepted responses (first or revised) as user/assistant pairs with the plain eval prompt
sft_gold.jsonl       gold solutions for the same items
summary.json         accepted, fixed_by_review, fix_rate, rejections, review rewrites, ...
```

Every response is appended to its file the moment it arrives, and each item's next request is worked out from those
files. So the run can be stopped at any point (Ctrl-C, a crash, a killed job) and only the requests in flight are lost.
Rerun the same command to resume. Ctrl-C exits at once and still rebuilds the last four files from what has been
written. `--force` starts over.

## Student-style rewrite (kk)

```bash
uv run src/prepare_student_style.py
uv run src/student_style_rewrite.py --teacher anthropic/claude-haiku-5-5
```

A teacher rewrites Haiku's reference solution in the student's own style. The system prompt is the instruction plus four
of the student's correct answers to other puzzles (fixed, so Anthropic caches it). The user prompt is the puzzle, the
reference solution and the student's four attempts at that puzzle, each marked with how its final answer scored.

- `prepare_student_style.py` writes `data/kk_student_style.jsonl`: the 2,674 puzzles of the self-rewrite SFT subset
  (`--train-set`) with Haiku's solution and the four `evaluate.py --train --all-runs` attempts (`--trials`,
  `r0`–`r3.jsonl`). It also
  writes `data/kk_student_style_examples.jsonl`, the few-shot examples (`EXAMPLES`, picked by hand). The base model's
  correct answers on 3+ people almost always contain a wrong step somewhere, so the teacher is told to copy their style
  but not their logic.
- **Accepted** means not empty, not truncated, correct, and not mentioning the reference, the attempts or the student.
  Each item gets up to `--max-tries` (3) teacher calls.

Output goes to `outputs/student_style/kk_<teacher>/`: `tries.jsonl` (every try, appended as it arrives; resume by
rerunning), `rewrites.jsonl`, `sft.jsonl`, `sft_gold.jsonl` and `summary.json` (including token use and cache reads).

## KK solving guides

```bash
uv run --env-file .env src/kk_guides.py      # ANTHROPIC_API_KEY in .env (gitignored)
```

One Claude Haiku 5.5 call per puzzle of the self-rewrite SFT subset (`~/Projects/kk_claude-haiku-5-5/rewrites.jsonl`,
2,674 puzzles, same order as its `train.jsonl`). The model gets fixed instructions, one worked example
(`data/kk_guide_example.txt`, for puzzle `3ppl_100`), the puzzle and its answer, and writes a fill-in solving guide: what
each statement means, and a step-by-step template whose blanks the student fills. Responses are appended to
`data/kk_guides.jsonl` (idx, id, people, names, answer, guide, finish_reason, usage) as they arrive; rerunning resumes and
`--force` starts over. Nothing is validated. `guided_generation.py` uses only the guide's "What each statement means" and
"Template" sections.

## Guided generation (kk)

```bash
uv run src/guided_generation.py --model hosted_vllm/Qwen/Qwen2.5-1.5B-Instruct --runs 8 \
    --model-args '{"api_base": "http://localhost:8000/v1", "temperature": 0.6}'
```

The student gets a step-by-step fill-in solving guide and writes the answer. The prompt (`GUIDED_PROMPT`) is built
from fixed instructions, rules and answer format, the dataset's question verbatim, and only the "What each statement
means" and "Template" sections of the generated guide. Correct answers are paired with the plain eval prompt, without the guide, so the model learns to solve unaided.

- **Items** are the puzzles with a guide in `--guides` (default `data/kk_guides.jsonl`, 2,674 puzzles; guides cut off for
  length are skipped), in the order of the self-rewrite subset's `train.jsonl`. Their question and gold solution come
  from `--items` (default `data/kk_train_haiku.jsonl`), joined on `id`. `--sample N` draws N of these (seed 0).
- **Tries, request args, scoring and resume** work as in `evaluate.py --train`: `--runs` is the maximum number of tries
  per item, try *k* + 1 goes only to unsolved items and is queued as soon as try *k* comes back,
  `--model-args` overrides the kk defaults, records are appended as answers arrive and an interrupted run resumes.
  Rerunning with a larger `--runs` gives unsolved items more tries. A request the server rejects (usually a prompt that
  does not fit the context) is recorded as empty with its `error` and not retried. `--force` starts over.

Output goes to `outputs/guided/<model>[_sample<N>][_limit<N>]/kk/` (`--out-dir` to change it):

```
r<k>.jsonl           try k's scored records (guided prompt, response, pred, correct), appended as answers arrive
summary.json         solve rate (overall and by people), the try that solved each item, requests, truncated, rejected
sft.jsonl            per solved item, its accepted response (correct, not empty, not truncated), with the eval prompt
sft_gold.jsonl       gold solutions for the same items
```

`--keep-guide-prompt` pairs the responses in `sft.jsonl` with the guided prompt instead.

## Data sources

IFEval (google-research@f8d6d14), IFBench (allenai/IFBench@cd189a9), MATH (aakaran/finetuning-with-sampling@b3af646),
MMLU-Pro (TIGER-Lab/MMLU-Pro@b189ec7), GPQA Diamond (Idavidrein/gpqa),
ARC-Challenge (allenai/ai2_arc@210d026; numeric option labels mapped to letters), MBPP full (google-research-datasets/mbpp@4bb6404;
`solution` is the reference code in a ```` ```python ```` block),
MuSiQue-Ans v1.0 (dgslibisey/MuSiQue@c8f4f8c, a mirror of the release files; the dev set is the test split, and `solution` is
built from the gold decomposition: one line per hop with its answer and supporting paragraph, then `Answer:`),
Knights and Knaves (K-and-K/knights-and-knaves@2f68547; `solution` in `kk_train.jsonl` is the dataset's step-by-step reasoning plus the CONCLUSION block).
`kk_train_haiku.jsonl` is the same with Claude Haiku 5.5's solution instead (`evaluate.py --train`, `reasoning_effort: medium`), kept
for the 6,018 puzzles it solved correctly with a single conclusion. `self_rewrite.py --bench kk` uses it as the reference, so
its `sft_gold.jsonl` holds Haiku's solutions and `--sample N` draws from these 6,018.
