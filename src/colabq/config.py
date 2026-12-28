"""Paths, settings and small file helpers shared by every part."""

import json
import os
from pathlib import Path

HOME = Path.home()
BACKEND = os.environ.get("COLABQ_BACKEND", "local")
STATE = Path(
    os.environ.get("COLABQ_STATE")
    or Path(os.environ.get("XDG_STATE_HOME") or HOME / ".local/state") / "colabq"
)
JOBS = STATE / "jobs"
SECRETS = Path(os.environ.get("COLABQ_SECRETS") or HOME / ".config/colabq")
SETTINGS = SECRETS / "settings.json"
SSH_KEY = SECRETS / "ssh_key"
CLI_SESSIONS = STATE / "colab-sessions.json"
WATCHER = STATE / "watcher.json"
RATES = STATE / "rates.json"
REMOTE = os.environ.get("COLABQ_REMOTE", "/content")
OVERHEAD_MIN = 15
FAKE_COLAB = os.environ.get("COLABQ_COLAB")


def private_dir(p):
    """Create a folder that only you can open.

    Args:
        p: The folder. Its permissions are left alone if it already exists.

    Returns:
        The folder as a Path.
    """
    p = Path(p)
    if not p.is_dir():
        p.mkdir(parents=True, exist_ok=True)
        p.chmod(0o700)
    return p


def read_json(p, default=None):
    """Read a JSON file.

    Args:
        p: The file to read.
        default: What to return if the file is missing or not valid JSON.

    Returns:
        The parsed value, or `default`.
    """
    try:
        return json.loads(Path(p).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def setting(name, default):
    """Look up a number in settings.json.

    COLABQ_NAME in the environment wins over the file.

    Args:
        name: The setting, for example "interval".
        default: The value to use if it is not set or not a number.

    Returns:
        The setting as a float.
    """
    value = os.environ.get(f"COLABQ_{name.upper()}")
    if value is None:
        value = read_json(SETTINGS, {}).get(name, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def write_json(p, value):
    """Replace a JSON file in one step, readable only by you.

    Args:
        p: The file to write.
        value: Anything `json.dumps` accepts.
    """
    write_secret(p, json.dumps(value, indent=1))


def write_secret(p, text):
    """Replace a file in one step, readable only by you.

    Args:
        p: The file to write. Its folder is created if needed.
        text: The new contents.
    """
    p = Path(p)
    private_dir(p.parent)
    tmp = p.with_name(f".{p.name}.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    tmp.replace(p)
