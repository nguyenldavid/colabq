"""Type a demo into a real shell. Run by record.sh, inside asciinema."""

import os
import random
import re
import sys
import time

import pexpect

PROMPT = "\x1b[1;32m$\x1b[0m "

SCENES = {
    "quickstart": [
        ("cat job.sh",),
        ("colabq submit job.sh", (r"\[y/N\] ", "y\r")),
        ("colabq status",),
        ("colabq logs 1 -f",),
        ("cat results/*",),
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
