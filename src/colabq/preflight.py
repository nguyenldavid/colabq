"""Checks at submit time that find mistakes before a machine costs anything."""

import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request

from . import config, hub, sync
from .directives import BadRequest
from .vm_runner import matcher

TIMEOUT = 10
PIP_TIMEOUT = 60
PYTHON = "3.13"
PLATFORM = "x86_64-manylinux_2_35"


def check(text, opts, folder):
    """Check a script, its --pip files and the Hugging Face addresses in it.

    Args:
        text: The script.
        opts: Its #COLAB options, as from `directives.parse_script`.
        folder: The project folder.

    Returns:
        Warnings for the user, as a list of lines.

    Raises:
        BadRequest: The job would fail.
    """
    return [*filter(None, [syntax(text), packages(opts, folder)]), *addresses(opts)]


def syntax(text):
    """Look for syntax errors in a shell script. Other scripts are not checked.

    Args:
        text: The script.

    Returns:
        A warning, or None. An old bash, as on macOS, does not know all of today's
        syntax, so what it finds is only a warning.

    Raises:
        BadRequest: bash cannot read the script.
    """
    first = text.partition("\n")[0]
    if first.startswith("#!") and not re.search(r"\b(ba|da)?sh\b", first):
        return None
    try:
        r = subprocess.run(["bash", "-n"], input=text.encode(errors="surrogateescape"),
                           capture_output=True, timeout=TIMEOUT)
        if not r.returncode:
            return None
        version = subprocess.run(["bash", "-c", "echo $BASH_VERSINFO"], capture_output=True,
                                 text=True, timeout=TIMEOUT).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = r.stderr.decode(errors="replace").strip().partition("\n")[0]
    found = f"syntax error in the script: {found.removeprefix('bash: ')}"
    if version.isdigit() and int(version) >= 4:
        raise BadRequest(found)
    return f"Perhaps a {found} (checked with bash {version or '?'})"


def packages(opts, folder):
    """Check that the versions in the --pip files can be installed together.

    uv works this out from the package index, for Colab's Python. Nothing is installed
    or built here.

    Args:
        opts: The #COLAB options.
        folder: The project folder.

    Returns:
        A warning if that could not be found out, or None.

    Raises:
        BadRequest: A file is missing or not copied, or its versions conflict.
    """
    files = opts["pip"]
    if not files:
        return None
    left_out = matcher(tuple(sync.patterns(folder)))
    for name in files:
        if not (folder / name).is_file():
            raise BadRequest(f"#COLAB --pip: there is no {name} in {folder}")
        if left_out(name):
            raise BadRequest(f"#COLAB --pip: {name} is one of the files not copied to Colab")
    names = " and ".join(files)
    if not (uv := shutil.which("uv") or shutil.which("uv", path=config.HOME / ".local/bin")):
        return f"Did not check the versions in {names}: that needs uv"
    known = config.read_json(config.STATE / "base-env" / f"{(opts['gpus'] or ['T4'])[0]}.json", {})
    python = ".".join(known.get("python", "").split(".")[:2])
    try:
        r = subprocess.run(
            [uv, "pip", "compile", "-q", "--no-build", "--no-python-downloads", "--color", "never",
             "--python-version", python or PYTHON, "--python-platform", PLATFORM, *files],
            cwd=folder, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            errors="replace", timeout=PIP_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired):
        return f"Could not check the versions in {names}: no answer from uv"
    if not r.returncode:
        return None
    why = r.stderr.partition("\nhint:")[0].removeprefix("error:")
    why = " ".join(re.sub(r"\n\s*cause:", ":", why).split())
    # Colab may still manage these: packages without a wheel, its own builds such as
    # torch 2.14.1+cu130, and limits on a Python version that is only assumed here.
    unsure = r"no usable wheels|building from source|==[\w.]+\+" + ("" if python else "|Python")
    if re.search("No solution found|Couldn't parse", why) and not re.search(unsure, why):
        raise BadRequest(f"#COLAB --pip {names}: {why}")
    return f"Could not check the versions in {names}: {why[:300]}"


def addresses(opts):
    """Check that every --data source and --save bucket can be reached.

    Args:
        opts: The #COLAB options.

    Returns:
        A list with a warning if Hugging Face did not answer. Empty if all is well.

    Raises:
        BadRequest: An address does not exist, or this sign-in may not read it.
    """
    urls = [("--data", url) for url, _ in opts["data"]]
    urls += [("--save", url) for _, url in opts["save"]]
    if not urls:
        return []
    token = hub.token()
    for option, url in urls:
        kind, repo, rev, sub = split(url)
        if "%" in repo:
            continue
        status, _ = ask(f"{kind}s/{repo}" + ("" if kind == "bucket" else "/auth-check"), token)
        if status in (401, 403, 404):
            hint = "" if token else ". If it is private, run: colabq login --hf-only"
            raise BadRequest(f"#COLAB {option}: {url} does not exist, or you have no access{hint}")
        if status == 200 and kind != "bucket" and (rev or sub):
            status, found = ask(f"{kind}s/{repo}/paths-info/{rev or 'main'}", token,
                                {"paths": [sub or "."]})
            if status == 404:
                raise BadRequest(f"#COLAB {option}: {repo} has no revision {rev or 'main'!r}")
            if status == 200 and sub and not found:
                raise BadRequest(f"#COLAB {option}: {repo} has no {sub!r}")
        if status != 200:
            return ["Could not check the hf:// addresses: no usable answer from Hugging Face"]
    return []


def split(url):
    """Split an hf:// address.

    Args:
        url: For example "hf://datasets/me/data@v1/part".

    Returns:
        A tuple of "dataset", "model" or "bucket", OWNER/NAME, revision and subfolder.
        The last two may be empty.
    """
    rest, kind = url.removeprefix("hf://"), "model"
    for name in ("dataset", "model", "bucket"):
        if rest.startswith(f"{name}s/"):
            kind, rest = name, rest[len(name) + 2:]
    parts = rest.strip("/").split("/")
    repo, _, rev = "/".join(parts[:2]).partition("@")
    return kind, repo, rev, "/".join(parts[2:])


def ask(path, token, body=None):
    """Send one request to Hugging Face.

    Args:
        path: The part of the address after /api/.
        token: The sign-in, or None.
        body: What to post as JSON, if anything.

    Returns:
        A tuple of the HTTP status and the answer. The status is 0 without a connection.
    """
    base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    request = urllib.request.Request(
        f"{base}/api/{path}", json.dumps(body).encode() if body else None,
        {"Content-Type": "application/json", "User-Agent": "colabq",
         **({"Authorization": f"Bearer {token}"} if token else {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as r:
            text = r.read()
            return r.status, json.loads(text) if body else None
    except urllib.error.HTTPError as e:
        return e.code, None
    except (OSError, ValueError):
        return 0, None
