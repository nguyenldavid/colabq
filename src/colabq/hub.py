"""Hugging Face sign-in, left to its own hf command."""

import os
import shutil
import subprocess

from . import config

INSTALL = "uv tool install huggingface_hub"


def command():
    """Find the hf command, also where uv and pipx put it.

    Returns:
        Its path, or None if it is not installed.
    """
    return shutil.which("hf") or shutil.which("hf", path=config.HOME / ".local/bin")


def token():
    """Ask hf for its current token, which it renews first if it expires within a day.

    Returns:
        The token, or None if `colabq login` has not turned this on, or hf is
        missing or signed out.
    """
    if not config.read_json(config.SETTINGS, {}).get("hf"):
        return None
    return current()


def current():
    """Return the token hf is signed in with, whether or not jobs may use it."""
    if not (hf := command()):
        return None
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    try:
        r = subprocess.run([hf, "auth", "token"], env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = r.stdout.split()
    return found[0] if r.returncode == 0 and found else None


def login():
    """Sign in with hf, in the browser, unless it is signed in already.

    Returns:
        True once jobs can use the sign-in.
    """
    if not (hf := command()):
        print(f"This needs Hugging Face's hf command. Run:\n  {INSTALL}")
        return False
    if not current():
        subprocess.run([hf, "auth", "login"])
        if not current():
            return False
    config.write_json(config.SETTINGS, {**config.read_json(config.SETTINGS, {}), "hf": True})
    return True
