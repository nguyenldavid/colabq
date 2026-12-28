"""Shared set-up: a private state folder, and small stand-ins. Import this first."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SRC = Path(__file__).resolve().parents[2] / "src"
TMP = tempfile.mkdtemp()
os.environ.update(COLABQ_STATE=f"{TMP}/state", COLABQ_SECRETS=f"{TMP}/secrets", COLABQ_WAIT="0")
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
