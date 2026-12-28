"""Shared set-up: a private state folder, and small stand-ins. Import this first."""
import contextlib
import io
import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SRC = Path(__file__).resolve().parents[2] / "src"
TMP = tempfile.mkdtemp()
os.environ.update(COLABQ_STATE=f"{TMP}/state", COLABQ_SECRETS=f"{TMP}/secrets", COLABQ_WAIT="0",
                  HF_ENDPOINT="http://127.0.0.1:9")
for name in ("COLABQ_BACKEND", "COLAB_APPROVE", "COLABQ_COLAB"):
    os.environ.pop(name, None)
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class Case(unittest.TestCase):
    def patch(self, target, name, value=mock.DEFAULT, **kw):
        p = mock.patch.object(target, name, value, **kw)
        self.addCleanup(p.stop)
        return p.start()

    def folder(self):
        return Path(tempfile.mkdtemp(dir=TMP)).resolve()

    def env(self, **values):
        p = mock.patch.dict(os.environ, values)
        p.start()
        self.addCleanup(p.stop)


def printed(stream="stdout"):
    """Return what the code under test has printed so far."""
    out = getattr(sys, stream)
    return out.text() if isinstance(out, Output) else ""


def meanwhile(*steps):
    """Do things in the background while the test runs a command.

    Args:
        *steps: Pairs of a test and an action. Each action follows once its test is true.
    """
    def run():
        for ready, act in steps:
            end = time.time() + 20
            while not ready():
                if time.time() > end:
                    return
                time.sleep(0.005)
            act()

    threading.Thread(target=run, daemon=True).start()


def ctrl_c():
    """Press Ctrl-C, as far as the code under test can tell."""
    os.kill(os.getpid(), signal.SIGINT)


class Output(io.TextIOWrapper):
    """Text output that also has a .buffer, as sys.stdout does."""

    def __init__(self):
        super().__init__(io.BytesIO(), encoding="utf-8", write_through=True)

    def text(self):
        return self.buffer.getvalue().decode()


@contextlib.contextmanager
def captured():
    out, err = Output(), Output()
    with mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
        yield out, err
