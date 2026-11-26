"""MBPP (500 test problems, full version): zero-shot, the task and its three test asserts in the prompt (as in the MBPP
paper), code in a ```python block. Correct means the last code block, run with the test setup code and the three
asserts in a fresh `python -I` process (temp working dir, 10 s limit, file/process functions disabled), exits cleanly.
No code block means no answer. The generated code runs on this machine: run it somewhere you don't mind that.
"""

import re
import subprocess
import sys
import tempfile

from . import accuracy

REQUEST = {"max_tokens": 2048}
RUNS = 3
METRIC = "accuracy"
summarize = accuracy
TIMEOUT = 10
PROMPT = """You are an expert Python programmer, and here is your task: {question} Your code should pass these tests:

{tests}

Write your solution as a single Python code block (```python ... ```)."""

# Disables the destructive parts of os, shutil and subprocess before the program runs (after human-eval's
# reliability_guard). Not a sandbox: it only stops honest mistakes, like a solution that deletes files.
GUARD = """import builtins, os, shutil, subprocess, sys
for _m, _names in ((os, "kill system putenv remove removedirs rmdir fchdir setuid fork forkpty killpg rename renames "
                        "truncate replace unlink fchmod fchown chmod chown chroot lchown chdir execv execve popen spawnv"),
                   (shutil, "rmtree move chown copyfile copytree"), (subprocess, "Popen run call check_call check_output")):
    for _n in _names.split():
        if hasattr(_m, _n):
            setattr(_m, _n, None)
builtins.exit = builtins.quit = None
"""


def prompt(item):
    return PROMPT.format(question=item["question"], tests="\n".join(item["tests"]))


def extract(response):
    """The last fenced code block (```python or bare ```), or None."""
    blocks = re.findall(r"```(?:[Pp]ython3?|py)?[ \t]*\n(.*?)```", response, re.DOTALL)
    return blocks[-1] if blocks else None


def score(item, response):
    code = extract(response)
    if code is None:
        return {"pred": None, "correct": False, "error": None}
    program = "\n\n".join([GUARD, item["setup"], code, *item["tests"]])
    with tempfile.TemporaryDirectory() as tmp:
        try:
            run = subprocess.run([sys.executable, "-I", "-c", program], cwd=tmp, capture_output=True, text=True,
                                 timeout=TIMEOUT, stdin=subprocess.DEVNULL)
            correct = run.returncode == 0
            error = None if correct else (run.stderr.strip().splitlines() or [f"exit code {run.returncode}"])[-1]
        except subprocess.TimeoutExpired:
            correct, error = False, "timeout"
    return {"pred": code, "correct": correct, "error": error}
