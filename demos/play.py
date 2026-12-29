"""Type a demo into a real shell. Run by record.sh, inside asciinema."""

import os
import random
import re
import sys
import time

import pexpect

PROMPT = "\x1b[1;32m$\x1b[0m "
ENDED = r"Colab machine stopped\r?\n"
CTRL_C = "\x03"

SCENES = {
    "quickstart": [
        ("cat job.sh",),
        ("colabq submit job.sh", (r"\[y/N\] ", "y\r")),
        ("colabq status",),
        ("colabq logs 1 -f",),
        ("cat results/*",),
    ],
    "data": [
        ("grep COLAB data.sh",),
        ("colabq submit --yes data.sh",),
        ("colabq logs 2 -f",),
    ],
    "queue": [
        ("tail -n 2 sweep.sh",),
        ("colabq submit --yes sweep.sh     # three jobs, one per learning rate",),
        ("colabq submit --yes --dependency=afterok:3 job.sh",),
        ("colabq status -w", (r"\d+%, [\d:]+ left[^%]*\d+%, [\d:]+ left", CTRL_C)),
        ("colabq cancel 4",),
        ("colabq cancel 3",),
    ],
    "inspect": [
        ("colabq submit --test-only --gpu a100,l4 --array 0-3 job.sh",),
        ("colabq show 1",),
        ("colabq history",),
        ("colabq doctor",),
    ],
    "shell": [
        ("colabq shell --gpu t4 --time 0:10:00", (r"\[y/N\] ", "y\r"), (r"Connected.*[#$] ", None),
         (None, "nvidia-smi\r"), (r"Processes:.*[#$] ", None), (None, "exit\r")),
    ],
}


def play(steps):
    """Type each command, answer its questions, and wait for the next prompt."""
    env = {**os.environ, "PS1": r"\[\e[1;32m\]$\[\e[0m\] ", "BASH_SILENCE_DEPRECATION_WARNING": "1"}
    sh = pexpect.spawn("/bin/bash", ["--norc", "--noprofile"], env=env, encoding="utf-8",
                       timeout=7200, dimensions=(26, 100))
    sh.logfile_read = sys.stdout
    sh.expect_exact(PROMPT)

    def keys(text):
        for c in text:
            sh.send(c)
            time.sleep(0 if c in "\r\x03" else random.uniform(0.03, 0.08))

    for command, *answers in steps:
        time.sleep(1)
        keys(command)
        time.sleep(0.4)
        keys("\r")
        for wait, reply in answers:
            if wait:
                sh.expect(re.compile(wait, re.DOTALL))
            time.sleep(1.5)
            if reply:
                keys(reply)
        sh.expect_exact(PROMPT)
    time.sleep(3)


play(SCENES[sys.argv[1]])
