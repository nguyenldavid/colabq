"""Everything that calls the `colab` command."""

import os
import re
import subprocess
import sys
from enum import StrEnum

from . import config

UNREACHABLE = 255


class Answer(StrEnum):
    """What asking for a machine can lead to."""

    GRANTED = "granted"
    FULL = "full"
    LIMIT = "limit"
    NOT_ENTITLED = "not entitled"
    SIGN_IN = "sign in"
    UNKNOWN = "unknown"


SAID = {
    "Allocation refused": Answer.LIMIT,
    "Backend rejected accelerator": Answer.NOT_ENTITLED,
    "Backend returned HTTP 503": Answer.FULL,
}
REASONS = {
    "Service Unavailable": Answer.FULL,
    "Too Many Requests": Answer.LIMIT,
    "Unauthorized": Answer.SIGN_IN,
    "Forbidden": Answer.SIGN_IN,
}
SIGN_IN_PROMPTS = ("No valid default credentials", "Enter the authorization code")


def auth():
    """Return how the Colab CLI keeps your sign-in: keyring, file or adc."""
    return config.read_json(config.SETTINGS, {}).get("auth", "keyring")


def base():
    """Return the start of every colab command, with colabq's own session list."""
    config.private_dir(config.STATE)
    command = [config.FAKE_COLAB] if config.FAKE_COLAB else [sys.executable, "-m", "colab_cli.cli"]
    if auth() == "adc":
        command.append("--auth=adc")
    return [*command, f"--config={config.CLI_SESSIONS}"]


def environ():
    """Return the environment for the Colab CLI: no retries, plain output.

    Its output library ignores COLUMNS without LINES when a variable such as
    FORCE_COLOR or GITHUB_ACTIONS is set, and wraps its messages at 80.
    """
    env = os.environ | {
        "COLAB_CLI_ASSIGN_RETRIES": "0",
        "COLAB_CLI_REQUEST_TIMEOUT": "150",
        "COLUMNS": "400",
        "LINES": "100",
        "NO_COLOR": "1",
        "TERM": "dumb",
    }
    if auth() == "file":
        env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    return env


def call(*args, timeout=90):
    """Run a colab command.

    Args:
        *args: The command and its arguments.
        timeout: Seconds to wait before giving up.

    Returns:
        A tuple of the exit code, or None on timeout, and the output.
    """
    try:
        r = subprocess.run(
            [*base(), *args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
            env=environ(),
        )
        return r.returncode, r.stdout
    except subprocess.TimeoutExpired as e:
        out = e.stdout or b""
        return None, out.decode(errors="replace") if isinstance(out, bytes) else out


def classify(code, out):
    """Work out what a finished `colab new` means.

    Only the CLI's own lines and the error at the end are read, because a
    traceback also quotes source code that mentions other errors.

    Args:
        code: Its exit code, or None if it timed out.
        out: Its output.

    Returns:
        An Answer.
    """
    if code == 0 and "Session READY" in out:
        return Answer.GRANTED
    lines = [x.strip(" │") for x in out.splitlines()]
    said = "\n".join(x for x in lines if x.startswith("[colab]"))
    for text, answer in SAID.items():
        if text in said:
            return answer
    if any(x.startswith(SIGN_IN_PROMPTS) for x in lines):
        return Answer.SIGN_IN
    error = " ".join(lines[-6:])
    if m := re.search(r"Failed to issue request (\w+) .*?: (.*)", error):
        method, reason = m.groups()
        for text, answer in REASONS.items():
            if text in reason:
                return answer
        if method == "GET":
            return Answer.FULL
    if "RefreshError" in error or "invalid_grant" in error:
        return Answer.SIGN_IN
    return Answer.UNKNOWN


def new(name, gpu, high_mem=False):
    """Ask Colab once for a machine.

    Args:
        name: The session name to give it.
        gpu: A GPU type, or "CPU" for none.
        high_mem: Whether to ask for the larger-memory machine.

    Returns:
        A tuple of the result, as from `classify`, and the CLI's output.
    """
    args = ["new", "-s", name]
    if gpu != "CPU":
        args += ["--gpu", gpu]
    if high_mem:
        args.append("--high-mem")
    code, out = call(*args, timeout=240)
    return classify(code, out), out


def sessions():
    """List the machines on this account.

    Returns:
        A dict of endpoint to session name, with "?" for machines colabq did not
        start. None if Colab could not be asked.
    """
    code, out = call("sessions")
    if code != 0:
        return None
    found = re.findall(r"^\[([^\]]+)\] (\S+) \| ", out, re.MULTILINE)
    return {endpoint: name for name, endpoint in found}


def alive(name):
    """Check whether a machine still exists.

    Args:
        name: The session name.

    Returns:
        True or False, or None if Colab could not be asked.
    """
    code, out = call("status", "-s", name)
    if f"Session '{name}' not found" in out:
        return False
    return True if code == 0 and f"[{name}]" in out else None


def stop(name):
    """Stop a machine.

    Args:
        name: The session name.

    Returns:
        True once the machine is confirmed gone.
    """
    call("stop", "-s", name, timeout=120)
    return alive(name) is False


def usage():
    """Read the account's balance and current use.

    Returns:
        A dict with "balance" in compute units, "rate" in units per hour and the
        number of "machines". None if Colab could not be asked.
    """
    code, out = call("usage", timeout=45)
    if code != 0:
        return None
    m = re.search(
        r"balance: ([\d.]+).*?rate: ([\d.]+)/hr.*?assignments: (\d+)", out, re.DOTALL
    )
    return m and {
        "balance": float(m[1]), "rate": float(m[2]), "machines": int(m[3])
    }


def ssh_key():
    """Return the path of a key used only for Colab, made on first use."""
    if not config.SSH_KEY.exists():
        config.private_dir(config.SECRETS)
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "colabq",
             "-f", str(config.SSH_KEY)],
            check=True, stdin=subprocess.DEVNULL,
        )
    return str(config.SSH_KEY)


def ssh_argv(name, *command):
    """Build a `colab ssh` command.

    Args:
        name: The session name.
        *command: A shell command to run. Without one, it opens a shell.

    Returns:
        The arguments as a list.
    """
    argv = [*base(), "ssh", "-s", name, "-i", ssh_key()]
    return [*argv, "--", *command] if command else argv


def ssh(name, command, stdin=None, stdout=None, timeout=600):
    """Run a shell command on the machine.

    Args:
        name: The session name.
        command: The shell command.
        stdin: A file to send. Nothing is sent by default.
        stdout: A file for the output, which is discarded by default.
        timeout: Seconds to wait before giving up.

    Returns:
        A CompletedProcess. Its return code is UNREACHABLE after a timeout.
    """
    try:
        return subprocess.run(
            ssh_argv(name, command),
            stdin=stdin if stdin is not None else subprocess.DEVNULL,
            stdout=stdout if stdout is not None else subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=timeout,
            env=environ(),
        )
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(e.cmd, UNREACHABLE, None, b"timed out")
