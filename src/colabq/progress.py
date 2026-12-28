"""Read progress bars out of a job's output, and tidy them for display.

The output file keeps every redraw exactly as it arrived. Nothing here changes it.
"""

import contextlib
import re
import threading
from pathlib import Path

from .vm_runner import interval

TAIL = 8192
UP = b"\x1b[A"
MOVES = re.compile(rb"(\n|\r|\x1b\[A)")
STYLE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x08")
OWN = "[colab] "
TQDM = re.compile(r"(\d+)%\|[^|]*\| *\S+/\S+ \[[\d:]+<([\d:?]+)")
COUNTING = re.compile(r"^(\w[\w ]*?):? +(\S+B) \[[\d:]+[,\]]")
KERAS = re.compile(r"^\s*(\d+)/(\d+) [\[━╸][^\d]*(?:ETA: *)?([\d:]+)?")
STEPS = re.compile(r"(?i)\b(epoch|step|iter|iteration|batch)\b[ :=\[]*(\d+) ?(?:/|of) ?(\d+)\b")


def collapse(data, live=False):
    """Keep what a terminal would still show: the last redraw of every bar.

    Args:
        data: Output, as bytes.
        live: Whether more output will follow on a terminal. The cursor is then left
            on the line where the output left it.

    Returns:
        The tidied output, as bytes.
    """
    if b"\r" not in data:
        return data
    rows, at, fresh = [b""], 0, False
    for part in MOVES.split(data):
        if part == b"\n":
            at += 1
            fresh = False
            if at == len(rows):
                rows.append(b"")
        elif part == b"\r":
            fresh = True
        elif part == UP:
            at = max(at - 1, 0)
        elif part:
            rows[at] = (b"" if fresh else rows[at]) + (part if part.strip() or not fresh else b"")
            fresh = False
    return b"\n".join(rows) + (UP * (len(rows) - 1 - at) if live else b"")


def seconds(text):
    """Return a time such as 1:02:03 in seconds, or None if it is not known."""
    if not text or "?" in text:
        return None
    total = 0
    for part in text.split(":"):
        total = total * 60 + int(part or 0)
    return total


def read(line):
    """Look for progress in one line.

    Args:
        line: The text, without colors.

    Returns:
        None if there is none. Otherwise a tuple of a short text, or "" for a bar that
        is complete, and the seconds left, or None if unknown.
    """
    own = line.startswith(OWN)
    line = line.removeprefix(OWN)
    label = line.partition(":")[0].lower() + " " if own else ""
    if m := TQDM.search(line):
        percent, left = int(m[1]), seconds(m[2])
    elif own:
        m = COUNTING.match(line)
        return (f"{m[1].lower()} {m[2]}", None) if m else None
    elif (m := KERAS.match(line)) and 0 < int(m[2]) >= int(m[1]):
        percent, left = 100 * int(m[1]) // int(m[2]), seconds(m[3])
    elif (m := STEPS.search(line)) and 1 < int(m[3]) >= int(m[2]):
        return f"{m[1].lower()} {m[2]}/{m[3]}", None
    else:
        return None
    if percent >= 100:
        return "", None
    if percent < 1:
        left = None  # the first steps are slow, so the estimate is far too long
    return f"{label}{percent}%" + (f", {interval(left)} left" if left is not None else ""), left


def latest(path):
    """Find the newest progress in a job's output.

    Args:
        path: The output file.

    Returns:
        A tuple of a short text such as "42%, 01:10 left" and the seconds left, or None
        if unknown. The text is "" if the output shows no progress.
    """
    try:
        with Path(path).open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - TAIL))
            text = f.read().decode(errors="replace")
    except (OSError, TypeError):
        return "", None
    lines = [x for x in re.split(r"[\r\n]+", STYLE.sub("", text)) if x.strip()]
    for i, line in enumerate(reversed(lines)):
        found = read(line)
        if found and (i == 0 or not line.startswith(OWN)):
            return found
    return "", None


@contextlib.contextmanager
def shown(meter):
    """Keep a meter up to date while the block runs.

    Args:
        meter: A `vm_runner.Meter`.
    """
    done = threading.Event()

    def loop():
        while not done.wait(0.25):
            meter.tick()

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        meter.end()
