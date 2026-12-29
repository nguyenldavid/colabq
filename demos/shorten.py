"""Shorten the waiting in a recording. The output itself is not changed.

The command that made it is left out, since it names a folder on this computer.

Usage: shorten.py IN.cast OUT.cast
"""

import json
import sys
from pathlib import Path

LONGEST = 14
PROMPT = "\x1b[1;32m$\x1b[0m "


def idle(text):
    """Return whether this only redraws a waiting line."""
    return "Waiting for" in text or ("PENDING" in text and "RUNNING" not in text)


head, *lines = Path(sys.argv[1]).read_text().splitlines()
head = json.loads(head)
head.pop("command", None)
events = [json.loads(x) for x in lines if not x.startswith("#")]
parts, waiting = [[]], False
for e in events:
    waiting = idle(e[2]) or (waiting and not e[2].strip("\r\x1b[K"))
    e[0] = e[0] * 0.02 if waiting else min(e[0], 2)
    parts[-1].append(e)
    if PROMPT in e[2]:
        parts.append([])
for part in parts:
    scale = min(1, LONGEST / (sum(e[0] for e in part) or 1))
    for e in part:
        e[0] = round(e[0] * scale, 4)
out = [json.dumps(head), *(json.dumps(e, ensure_ascii=False) for p in parts for e in p)]
Path(sys.argv[2]).write_text("\n".join(out) + "\n")
