"""Copy the submit folder to the Colab machine, and changed files back."""

import filecmp
import json
import os
import shutil
import tarfile
from pathlib import Path

from .directives import MAX_FILE
from .vm_runner import add_file, matcher, scan

MAX_TOTAL = 2**30
ALWAYS = [
    ".git", ".venv", "venv", "node_modules", "__pycache__", "*.pyc",
    "colabq-saved", ".ipynb_checkpoints", ".ssh", ".config", ".cache", ".gnupg", ".aws", ".kube",
]
SECRET = [
    ".env", ".env.*", ".netrc", "*.pem", "*.key", "id_rsa*", "id_ed25519*", "id_ecdsa*",
    "credentials.json", "service-account*.json",
]


class SyncError(Exception):
    """The folder cannot be copied. The message is for the user."""


def patterns(workdir):
    """List what stays on this computer.

    A line such as `!.env` in .colabignore allows a file refused by default.

    Args:
        workdir: The project folder.

    Returns:
        Patterns for `vm_runner.matcher`.
    """
    f = Path(workdir) / ".colabignore"
    extra = [x.strip() for x in f.read_text().splitlines()] if f.is_file() else []
    allowed = {x[1:] for x in extra if x.startswith("!")}
    return [
        *(x for x in ALWAYS + SECRET if x not in allowed),
        *(x for x in extra if x and x[0] not in "#!"),
    ]


def select(workdir):
    """Choose the files to send.

    Args:
        workdir: The project folder.

    Returns:
        A tuple of path to [size, modified time in ns], and a list of [reason, path]
        for files that stay behind although no pattern of yours names them.

    Raises:
        SyncError: The folder is over the size limit.
    """
    ignore = patterns(workdir)
    secret = matcher(tuple(x for x in ignore if x in SECRET))
    files, left_out = {}, []
    for rel, sig in sorted(scan(workdir, [x for x in ignore if x not in SECRET]).items()):
        if secret(rel):
            left_out.append(["may hold secrets", rel])
        elif sig[0] > MAX_FILE:
            left_out.append(["over 100 MB", rel])
        else:
            files[rel] = sig
    total = sum(size for size, _ in files.values())
    if total > MAX_TOTAL:
        raise SyncError(
            f"the submit folder has {total / 1e9:.1f} GB to copy; the limit is 1 GB. "
            "List data folders in .colabignore and load them with #COLAB --data."
        )
    return files, left_out


def push(workdir, out, say):
    """Pack the project folder for the machine.

    Args:
        workdir: The project folder.
        out: A binary file that receives the compressed tar.
        say: Called with each message for the job's output.

    Returns:
        A dict of path to [size, modified time in ns], as sent.

    Raises:
        SyncError: The folder is over the size limit.
    """
    files, left_out = select(workdir)
    for why, rel in left_out:
        say(f"Not copied, {why}: {rel}")
    total = sum(size for size, _ in files.values())
    with tarfile.open(fileobj=out, mode="w:gz", compresslevel=1) as tar:
        for rel in list(files):
            try:
                with (Path(workdir) / rel).open("rb") as f:
                    st = os.fstat(f.fileno())
                    data = f.read(st.st_size)
            except OSError as e:
                say(f"Not copied, {e.strerror}: {rel}")
                del files[rel]
                continue
            files[rel] = [st.st_size, st.st_mtime_ns]
            add_file(tar, rel, data, st.st_mode & 0o777, st.st_mtime)
    say(f"Copied {len(files)} files ({total / 1e6:.1f} MB)")
    return files


def signature(p):
    """Return a file's [size, modified time in ns]."""
    st = Path(p).stat()
    return [st.st_size, st.st_mtime_ns]


def same_content(a, b):
    """Return whether two files can be read and hold the same bytes."""
    try:
        return filecmp.cmp(a, b, shallow=False)
    except OSError:
        return False


def pull(tar_path, workdir, known, job_id, say):
    """Apply a pack of changed files from the machine.

    A file you changed here since it was last copied is never overwritten: the
    job's version goes next to it as NAME.jobID.

    Args:
        tar_path: The pack, as written by `vm_runner.pack`.
        workdir: The project folder.
        known: Path to signature of the files as last copied. Updated in place.
        job_id: The job's ID.
        say: Called with each message for the job's output.

    Returns:
        The pack's ID, which tells the machine that it arrived.

    Raises:
        SyncError: The pack is not readable.
    """
    root = Path(workdir).resolve()
    ignored = matcher(tuple(patterns(workdir)))
    with tarfile.open(tar_path, "r:gz") as tar:
        first = tar.next()
        if first is None or first.name != "./meta":
            raise SyncError("unreadable copy from the machine")
        meta = json.loads(tar.extractfile(first).read())
        for info in tar:
            rel = info.name.removeprefix("files/")
            if not info.isreg() or rel == info.name:
                continue
            parts = rel.split("/")
            if rel.startswith("/") or ".." in parts or "" in parts:
                say(f"Skipped unsafe path: {rel!r}")
                continue
            if ignored(rel):
                say(f"Not copied back, on the ignore list: {rel}")
                continue
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.parent.resolve().is_relative_to(root) or dest.is_dir():
                say(f"Skipped unsafe path: {rel!r}")
                continue
            target = dest
            tmp = dest.with_name(f".{dest.name}.part{job_id}")
            try:
                with tmp.open("wb") as f:
                    shutil.copyfileobj(tar.extractfile(info), f, 2**20)
                if dest.is_symlink() or (
                    dest.exists()
                    and known.get(rel) != signature(dest)
                    and not same_content(dest, tmp)
                ):
                    say(f"{rel} changed here too; the job's copy is {rel}.job{job_id}")
                    target = dest.with_name(f"{dest.name}.job{job_id}")
                tmp.chmod(info.mode & 0o777)
                os.utime(tmp, (info.mtime, info.mtime))
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
            if target is dest:
                known[rel] = signature(dest)
    for p in meta["too_big"]:
        limit = meta.get("max_file", MAX_FILE) / 2**20
        say(f"Not copied back, over {limit:.0f} MB: {p} (see #COLAB --save and --max-file)")
    return meta["id"]
