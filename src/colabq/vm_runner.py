"""Runs on the Colab machine. Standard library only; copied there per job.

Everything lives beside this file: job.json, the job script, the log and the
result. The job is a separate process, so it survives lost connections.
"""

import contextlib
import fnmatch
import functools
import http.client
import importlib.metadata
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF = "huggingface_hub>=2,<3"
MORE = 75
SAVE_EVERY = float(os.environ.get("COLABQ_SAVE_EVERY", "600"))
START_WAIT = float(os.environ.get("COLABQ_START_WAIT", "60"))
STOP_GRACE = 30
LIST = ".colabq-files.json"


def path(name):
    """Return the full path of a file beside this one."""
    return HERE / name


def load(name, default=None):
    """Read a JSON file beside this one.

    Args:
        name: The file's name.
        default: What to return if it does not exist.

    Returns:
        The parsed value, or `default`.
    """
    try:
        return json.loads(path(name).read_text())
    except FileNotFoundError:
        return default


def store(name, value):
    """Replace a JSON file beside this one in one step.

    Args:
        name: The file's name.
        value: Anything `json.dumps` accepts.
    """
    tmp = path(name + ".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path(name))


@functools.lru_cache
def matcher(patterns):
    """Compile ignore patterns into one test.

    Args:
        patterns: A tuple of shell patterns. One without a slash matches any part
            of the path; one with a slash matches from the top.

    Returns:
        A function that takes a path relative to the project folder and returns
        True if a pattern matches.
    """
    names, globs, rooted = set(), [], []
    for p in patterns:
        p = p.rstrip("/")
        if "/" in p:
            p = p.lstrip("/")
            rooted += [fnmatch.translate(p), re.escape(p) + "/"]
        elif any(c in p for c in "*?["):
            globs.append(fnmatch.translate(p))
        else:
            names.add(p)
    glob = re.compile("|".join(globs)).match if globs else None
    top = re.compile("|".join(rooted)).match if rooted else None

    def ignored(rel):
        parts = rel.split("/")
        return bool(
            not names.isdisjoint(parts)
            or (glob and any(map(glob, parts)))
            or (top and top(rel))
        )

    return ignored


def scan(root, patterns):
    """List the regular files in a folder. Symbolic links are left out.

    Args:
        root: The folder.
        patterns: What to skip, as for `matcher`.

    Returns:
        A dict of relative path to [size, modified time in ns].
    """
    ignored = matcher(tuple(patterns))
    found = {}
    folders = [(root, "")]
    while folders:
        folder, prefix = folders.pop()
        with contextlib.suppress(OSError), os.scandir(folder) as entries:
            for entry in entries:
                rel = prefix + entry.name
                if ignored(rel):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    folders.append((entry.path, rel + "/"))
                elif entry.is_file(follow_symlinks=False):
                    with contextlib.suppress(OSError):
                        st = entry.stat(follow_symlinks=False)
                        found[rel] = [st.st_size, st.st_mtime_ns]
    return found


def check_saved(folder):
    """Compare a downloaded --save folder with the list from its last complete upload.

    Args:
        folder: The folder. The list is removed from it.

    Returns:
        A tuple of the number of files and a warning for each that does not match.
    """
    listed = Path(folder) / LIST
    want = json.loads(listed.read_text()) if listed.exists() else {}
    listed.unlink(missing_ok=True)
    have = {p: sig[0] for p, sig in scan(folder, ()).items()}
    return len(have), [
        f"Warning: {p} is {'not the size it had' if p in have else 'missing'}"
        " after the last complete upload"
        for p in sorted(want) if have.get(p) != want[p]
    ]


def add_file(tar, name, data, mode=0o600, mtime=0):
    """Add a file to a tar.

    Args:
        tar: The open TarFile.
        name: The path in the tar.
        data: The contents, as bytes.
        mode: The permissions.
        mtime: The modified time, in seconds.
    """
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = len(data), mode, mtime
    tar.addfile(info, io.BytesIO(data))


def baseline():
    """Record the files as they arrived, so that only changes go back."""
    job = load("job.json")
    store("manifest.json", scan(job["workdir"], job["ignore"]))


def pack(ack="", large=""):
    """Write a tar of changed files to standard output.

    Files over the job's "large" size are left for a pack of their own at the end, so
    that a changing checkpoint is not sent every few minutes.

    Args:
        ack: The ID of the last pack that arrived. Its files are not sent again.
        large: Not empty to send large files too. The script must have ended.
    """
    job = load("job.json")
    pending = load("pending.json")
    if pending and pending["id"] == ack:
        store("manifest.json", pending["files"])
    before = load("manifest.json", {})
    now = scan(job["workdir"], job["ignore"])
    changed = [p for p, sig in sorted(now.items()) if before.get(p) != sig]
    big = {p for p in changed if now[p][0] > job["max_file"]}
    late = {p for p in changed if p not in big and now[p][0] > job.get("large", job["max_file"])}
    if not large:
        for p in late:
            del now[p]
    pack_id = str(time.time_ns())
    meta = {"id": pack_id, "too_big": sorted(big), "max_file": job["max_file"]}
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz", compresslevel=1) as tar:
        add_file(tar, "./meta", json.dumps(meta).encode())
        for rel in changed:
            if rel in big or rel not in now:
                continue
            if rel in late:
                with (Path(job["workdir"]) / rel).open("rb") as f:
                    tar.addfile(tar.gettarinfo(arcname="files/" + rel, fileobj=f), f)
                continue
            try:
                with (Path(job["workdir"]) / rel).open("rb") as f:
                    data = f.read()
                    st = os.fstat(f.fileno())
            except OSError:
                now.pop(rel, None)
                continue
            add_file(tar, "files/" + rel, data, st.st_mode & 0o777, st.st_mtime)
    sys.stdout.buffer.flush()
    store("pending.json", {"id": pack_id, "files": now})


def interval(seconds):
    """Return seconds as MM:SS, or H:MM:SS from an hour, as tqdm does."""
    minutes, s = divmod(int(seconds), 60)
    h, m = divmod(minutes, 60)
    return f"{h}:{m:02}:{s:02}" if h else f"{m:02}:{s:02}"


def size(n):
    """Return a number of bytes as text, such as 12.3MB."""
    for unit in ("B", "kB", "MB"):
        if n < 1000:
            return f"{n:.3g}{unit}"
        n /= 1000
    return f"{n:.1f}GB"


def bar(label, elapsed, done=None, total=None):
    """Draw one line of progress in the style of tqdm.

    Args:
        label: What is being done.
        elapsed: Seconds since it began.
        done: Bytes so far, or None if that cannot be seen.
        total: Bytes in all, or None if unknown.

    Returns:
        The text.
    """
    if done is None:
        return f"{label}{f' {size(total)}' if total else ''} [{interval(elapsed)}]"
    speed = done / elapsed if elapsed > 0 else 0
    if not total:
        return f"{label}: {size(done)} [{interval(elapsed)}, {size(speed)}/s]"
    done = min(done, total)
    eighths = int(80 * done / total)
    blocks = "█" * (eighths // 8) + ("▏▎▍▌▋▊▉"[eighths % 8 - 1] if eighths % 8 else "")
    left = interval((total - done) / speed) if speed else "?"
    return (f"{label}: {100 * done // total:3.0f}%|{blocks:<10}| {size(done)}/{size(total)} "
            f"[{interval(elapsed)}<{left}, {size(speed)}/s]")


class Meter:
    """Redraws a line of progress about once a second.

    Draws nothing in the first two seconds, so short steps stay quiet.
    """

    def __init__(self, write, label, measure=None, total=None):
        """Start the clock.

        Args:
            write: Called with the text to add to the output.
            label: What is being done.
            measure: Returns the bytes so far. None if that cannot be seen.
            total: Bytes in all, if known.
        """
        self.write, self.label, self.measure, self.total = write, label, measure, total
        self.start = time.time()
        self.next = self.start + 2
        self.width = 0

    def tick(self):
        """Redraw if it is time."""
        if time.time() >= self.next:
            self.draw()

    def draw(self):
        """Redraw now. A slow measurement is made less often."""
        before = time.time()
        with contextlib.suppress(OSError, ValueError):
            text = bar(self.label, before - self.start, self.measure and self.measure(), self.total)
            self.write(f"\r[colab] {text:<{self.width}}")
            self.width = len(text)
        self.next = time.time() + max(1, 10 * (time.time() - before))

    def end(self):
        """Finish the line, if one was drawn."""
        if self.width:
            self.draw()
            self.write("\n")


def disk_use(folder):
    """Return the bytes a folder takes on disk, partly written files included."""
    total = 0
    for parent, _, names in os.walk(folder):
        for name in names:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(parent, name)).st_blocks * 512  # noqa: PTH118
    return total


NOTEBOOK_ONLY = ("MPLBACKEND", "JPY_PARENT_PID", "GIT_PAGER", "PAGER", "CLICOLOR", "TERM")


class Failed(Exception):
    """The job cannot start. The message goes to its output."""


class Runner:
    """Runs one job: downloads, the script, uploads and the time limit."""

    def __init__(self):
        """Read job.json and prepare the script's environment."""
        self.job = load("job.json")
        self.deadline = time.time() + self.job["limit"]
        self.log = path("log").open("ab", buffering=0)
        self.env = {k: v for k, v in os.environ.items() if k not in NOTEBOOK_ONLY}
        self.env.update(self.job["env"])
        self.env["PATH"] = f"{path('bin')}:{os.environ.get('PATH', '')}"
        self.env["PYTHONUNBUFFERED"] = "1"
        self.env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        self.env.setdefault("HF_HUB_DISABLE_UPDATE_CHECK", "1")
        self.env.setdefault("TQDM_MININTERVAL", "1")
        if path("hf_token").exists() and "HF_TOKEN" not in self.job["env"]:
            self.env["HF_TOKEN"] = path("hf_token").read_text().strip()
        self.hf_dir = None
        self.listed = {}
        self.saving = threading.Lock()

    def say(self, text):
        """Write a line of colabq's own to the job's output, below an unfinished bar."""
        with path("log").open("rb") as f:
            unfinished = f.seek(0, 2) and f.seek(-1, 2) >= 0 and f.read() != b"\n"
        self.log.write(f"{chr(10) if unfinished else ''}[colab] {text}\n".encode())

    def meter(self, label, measure=None, total=None):
        """Return a Meter that draws in the job's output."""
        return Meter(lambda text: self.log.write(text.encode()), label, measure, total)

    def run(self, argv, stop_early=True, meter=None, **kw):
        """Run a command with its output in the log.

        Args:
            argv: The command.
            stop_early: Whether a cancellation or the time limit stops it.
            meter: A Meter to keep up to date meanwhile. The command's output then
                follows below it, once the command has ended.
            **kw: Passed to `subprocess.Popen`.

        Returns:
            A tuple of the exit code and why it was stopped: "cancelled", "timeout"
            or None.
        """
        held = tempfile.TemporaryFile() if meter else None
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=held or self.log,
            stderr=subprocess.STDOUT,
            env=self.env,
            start_new_session=True,
            **kw,
        )
        why = None
        while proc.poll() is None:
            if stop_early and (why := self.told_to_stop()):
                self.kill(proc)
                break
            if meter:
                meter.tick()
            time.sleep(0.5)
        if meter:
            meter.end()
            with held:
                held.seek(0)
                shutil.copyfileobj(held, self.log)
        return proc.wait(), why

    def told_to_stop(self):
        """Return "cancelled", "timeout" or None."""
        if path("cancel").exists():
            return "cancelled"
        return "timeout" if time.time() >= self.deadline else None

    def kill(self, proc):
        """Stop a command and everything it started, by force after a grace period.

        Args:
            proc: The Popen object. It must lead its own process group.
        """
        for sig, wait in ((signal.SIGTERM, STOP_GRACE), (signal.SIGKILL, 10)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                return
            end = time.time() + wait
            while time.time() < end:
                proc.poll()
                try:
                    os.killpg(proc.pid, 0)
                except (ProcessLookupError, PermissionError):
                    return
                time.sleep(0.2)

    def hf(self, name="hf"):
        """Return the path of a Hugging Face tool, installed on first use.

        The tools get an environment of their own, so they never change the packages
        your script uses.

        Args:
            name: The program in that environment.

        Returns:
            The program's full path.

        Raises:
            Failed: The tools could not be installed.
        """
        if ready := os.environ.get("COLABQ_HF_BIN"):
            return f"{ready}/{name}"
        if not self.hf_dir:
            env = str(path("hf-env"))
            if shutil.which("uv"):
                steps = [
                    ["uv", "venv", "-q", env],
                    ["uv", "pip", "install", "-q", "-p", env, HF],
                ]
            else:
                steps = [
                    [sys.executable, "-m", "venv", env],
                    [env + "/bin/pip", "install", "-q", HF],
                ]
            for step in steps:
                if self.run(step)[0]:
                    raise Failed("could not install the Hugging Face tools")
            self.hf_dir = env + "/bin"
        return f"{self.hf_dir}/{name}"

    def install(self):
        """Install the --pip files next to the packages this machine came with.

        Returns:
            Why it was stopped early, or None.

        Raises:
            Failed: The packages could not be installed.
        """
        files = self.job.get("pip", [])
        if not files:
            return None
        names = " and ".join(files)
        self.say(f"Installing the packages in {names}")
        start = time.time()
        if shutil.which("uv"):
            argv = ["uv", "pip", "install", "-q", "--system"]
        else:
            argv = [sys.executable, "-m", "pip", "install", "-q"]
        argv += [x for name in files for x in ("-r", name)]
        code, why = self.run(argv, meter=self.meter("Installing"), cwd=self.job["workdir"])
        if why:
            return why
        if code:
            raise Failed(f"could not install the packages in {names}")
        self.say(f"Installed in {time.time() - start:.0f}s")
        return None

    def fetch(self, url, dest):
        """Download one --data source.

        Args:
            url: An hf:// address.
            dest: The folder to fill.

        Returns:
            Why it was stopped early, or None.

        Raises:
            Failed: The download did not work.
        """
        Path(dest).mkdir(parents=True, exist_ok=True)
        self.say(f"Downloading {url} to {dest}")
        start, total = time.time(), None
        rest = url.removeprefix("hf://")
        if rest.startswith("buckets/"):
            argv = [self.hf(), "buckets", "sync", url, dest, "-q"]
        else:
            kind = "model"
            for prefix in ("datasets/", "models/"):
                if rest.startswith(prefix):
                    kind, rest = prefix[:-2], rest[len(prefix) :]
            parts = rest.split("/")
            repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
            repo, _, rev = repo.partition("@")
            total = self.check_space(repo, kind, rev, sub, dest)
            argv = [self.hf(), "download", repo, "-q", "--repo-type", kind]
            argv += ["--local-dir", dest]
            if rev:
                argv += ["--revision", rev]
            if sub:
                argv += ["--include", sub, "--include", sub + "/*"]
        had = disk_use(dest)
        meter = self.meter("Downloading", lambda: max(0, disk_use(dest) - had), total)
        code, why = self.run(argv, meter=meter)
        if why:
            return why
        if code:
            raise Failed(f"could not download {url}")
        self.say(f"Downloaded in {time.time() - start:.0f}s")
        return None

    def check_space(self, repo, kind, rev, sub, dest):
        """Check that a download fits before it starts.

        Args:
            repo: The repository, as OWNER/NAME.
            kind: "dataset" or "model".
            rev: A revision, or "" for the default one.
            sub: A folder or file in it, or "" for everything.
            dest: The folder it will go to.

        Returns:
            Its size in bytes.

        Raises:
            Failed: It does not fit, or its size cannot be read.
        """
        code = (
            "import sys; from huggingface_hub import HfApi\n"
            "r,k,v,s=sys.argv[1:]\n"
            "i=HfApi().repo_info(r,repo_type=k,revision=v or None,files_metadata=True)\n"
            "print(sum(f.size or 0 for f in i.siblings"
            " if not s or f.rfilename==s or f.rfilename.startswith(s+'/')))"
        )
        out = subprocess.run(
            [self.hf("python"), "-c", code, repo, kind, rev, sub],
            env=self.env,
            capture_output=True,
            text=True,
        )
        if out.returncode:
            last = (out.stderr.strip().splitlines() or ["unknown error"])[-1]
            raise Failed(f"could not read {repo}: {last}")
        need, free = int(out.stdout), shutil.disk_usage(dest).free
        self.say(f"{need / 1e9:.1f} GB to download, {free / 1e9:.0f} GB free")
        if need > free * 0.95:
            raise Failed(f"{repo} does not fit on this machine's disk")
        return need

    def save(self, stop_early=True, show=False):
        """Upload every --save folder.

        Args:
            stop_early: Whether a cancellation or the time limit stops it.
            show: Whether to draw progress. Not while the script writes output too.

        Returns:
            True if all of them worked.
        """
        ok = True
        with self.saving:
            for src, dest in self.job["save"]:
                before = scan(src, ())
                sync = [self.hf(), "buckets", "sync"]
                total = sum(sig[0] for sig in before.values())
                meter = self.meter("Saving", total=total) if show else None
                code, _ = self.run([*sync, src, dest, "-q"], stop_early, meter)
                after = scan(src, ())
                sizes = {p: sig[0] for p, sig in after.items() if before.get(p) == sig}
                if not code and self.listed.get(dest) != sizes:
                    folder = path("list")
                    folder.mkdir(exist_ok=True)
                    (folder / LIST).write_text(json.dumps(sizes))
                    code, _ = self.run([*sync, str(folder), dest, "-q"], stop_early)
                    self.listed[dest] = None if code else sizes
                if code:
                    ok = False
                    self.say(f"Could not save {src} to {dest}")
        return ok

    def restore(self):
        """Download every --save folder, as an earlier attempt left it.

        Each upload is followed by a list of the files that did not change during
        it. Files that do not match the list are named in the output.

        Returns:
            Why it was stopped early, or None.

        Raises:
            Failed: A download did not work. Starting without it could replace good
                checkpoints with new ones.
        """
        for src, dest in self.job["save"]:
            why = self.fetch(dest, src)
            if why:
                return why
            count, warnings = check_saved(src)
            self.say(f"Restored {count} saved files to {src}")
            for text in warnings:
                self.say(text)
        return None

    def save_loop(self, done):
        """Upload at regular times.

        Args:
            done: An Event that is set when the script has ended.
        """
        while not done.wait(SAVE_EVERY):
            self.save()

    def main(self):
        """Run the job from downloads to the last upload.

        Returns:
            A tuple of the exit code, why it was stopped or None, and whether the
            last upload worked.

        Raises:
            Failed: The job could not start.
        """
        self.say(f"Machine ready: {self.machine()}")
        if why := self.install():
            return 1, why, True
        for url, dest in self.job["data"]:
            why = self.fetch(url, dest)
            if why:
                return 1, why, True
        for src, _ in self.job["save"]:
            Path(src).mkdir(parents=True, exist_ok=True)
        if self.job.get("restore") and (why := self.restore()):
            return 1, why, True
        if self.job["save"] and not self.save():
            raise Failed("the --save bucket does not work; job not started")
        done = threading.Event()
        if self.job["save"]:
            threading.Thread(target=self.save_loop, args=(done,), daemon=True).start()
        if self.job["interactive"]:
            while not (why := self.told_to_stop()):
                time.sleep(0.5)
            code = 0
        else:
            script = path("script")
            script.chmod(0o700)
            code, why = self.run([script, *self.job["args"]], cwd=self.job["workdir"])
        done.set()
        saved = self.save(stop_early=False, show=True) if self.job["save"] else True
        return (128 - code if code < 0 else code), why, saved

    def machine(self):
        """Describe this machine, and warn if it is smaller than asked for."""
        gpu = nvidia_smi("--query-gpu=name,memory.total", "--format=csv,noheader").strip()
        cpus = os.cpu_count() or 1
        try:
            mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        except (ValueError, OSError):
            mem = 0
        want = self.job.get("want", {})
        for name, need, have in (
            ("CPUs", want.get("cpus", 0), cpus),
            ("GB of memory", want.get("mem_gb", 0), mem),
        ):
            if need > have * 1.05 + 0.5:
                self.say(f"Warning: asked for {need:g} {name}, got {have:.0f}")
        free = shutil.disk_usage(HERE).free / 1e9
        return f"{gpu or 'no GPU'}, {cpus} CPUs, {mem:.0f} GB memory, {free:.0f} GB disk free"


def nvidia_smi(*args):
    """Return what nvidia-smi prints, or "" without a GPU."""
    if not shutil.which("nvidia-smi"):
        return ""
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True).stdout


def environment():
    """Describe the software here, so that runs can be compared.

    Returns:
        A dict with "python", "gpu", "driver", "cuda" and "packages", a dict of name
        to version. The GPU's fields are None without one.
    """
    text = nvidia_smi()
    driver = re.search(r"Driver Version: *(\S+)", text)
    cuda = re.search(r"CUDA[^|]*?Version: *(\S+)", text)
    packages = {
        d.metadata["Name"]: d.version for d in importlib.metadata.distributions() if d.metadata
    }
    return {
        "python": sys.version.split()[0],
        "gpu": nvidia_smi("--query-gpu=name", "--format=csv,noheader").strip() or None,
        "driver": driver and driver[1],
        "cuda": cuda and cuda[1],
        "packages": {k: packages[k] for k in sorted(filter(None, packages), key=str.lower)},
    }


def run():
    """Run the job once and record how it ended. Does nothing the second time."""
    try:
        with path("started").open("x") as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        return
    subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "release"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    with contextlib.suppress(Exception):
        store("base.json", environment())
    runner = Runner()
    try:
        code, why, saved = runner.main()
    except Exception as e:
        runner.say(f"Failed: {e if isinstance(e, Failed) else repr(e)}")
        code, why, saved = 1, "setup", True
    result = {"code": code, "why": why, "saved": saved}
    with contextlib.suppress(Exception):
        result["environment"] = environment()
    store("exit.json", result)


def wait_started():
    """Wait up to a minute for the notebook cell to start the job."""
    for _ in range(int(START_WAIT * 10)):
        if path("started").exists():
            return
        time.sleep(0.1)
    sys.exit("the job did not start")


def over():
    """Check whether the job has ended, also if its runner was killed.

    Returns:
        True once exit.json exists. It is written here if the runner is gone.
    """
    if path("exit.json").exists():
        return True
    try:
        pid = int(path("started").read_text() or 0)
    except FileNotFoundError:
        return False
    if not pid or running(pid):
        return False
    if not path("exit.json").exists():
        with path("log").open("a") as f:
            f.write(
                "[colab] The job was killed on the machine, perhaps for using too much memory\n"
            )
        store("exit.json", {"code": 137, "why": "killed", "saved": True})
    return True


def running(pid):
    """Return whether a process is alive. One that has ended but lingers is not."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return not Path("/proc/self").exists()


def in_touch():
    """Note that colabq was here, so the machine is not released yet."""
    path("contact").touch()


def release():
    """Give the machine back if nobody collects the results.

    Covers a computer that is asleep or gone when the job ends: without this the
    machine would keep using compute units. Uses the same request as Colab's
    google.colab.runtime.unassign().
    """
    wait = load("job.json")["release_after"]
    while not over():
        time.sleep(min(wait, 30))
    while True:
        marks = (path("exit.json"), path("contact"))
        left = max(p.stat().st_mtime for p in marks if p.exists()) + wait - time.time()
        if left <= 0:
            break
        time.sleep(min(left, 30))
    conn = http.client.HTTPConnection(os.environ["TBE_RUNTIME_ADDR"], timeout=30)
    conn.request("POST", "/unassign")
    print(conn.getresponse().status)


def follow(offset, seconds):
    """Stream the log, then exit with 0 if the job is over and MORE if not.

    Args:
        offset: The byte to start from.
        seconds: How long to stay.
    """
    end = time.time() + seconds
    while True:
        in_touch()
        finished = over()
        with contextlib.suppress(FileNotFoundError), path("log").open("rb") as f:
            f.seek(offset)
            while chunk := f.read(65536):
                offset += len(chunk)
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
        if finished:
            sys.exit(0)
        if time.time() >= end:
            sys.exit(MORE)
        time.sleep(0.5)


def main(command, *args):
    """Run one of the commands the launcher sends.

    Args:
        command: Its name.
        *args: Its arguments, as text.
    """
    if command in ("pack", "result"):
        in_touch()
    match command:
        case "run":
            run()
        case "wait-started":
            wait_started()
        case "release":
            release()
        case "follow":
            follow(int(args[0]), float(args[1]))
        case "baseline":
            baseline()
        case "pack":
            pack(*args)
        case "cancel":
            path("cancel").touch()
        case "result":
            result = load("exit.json")
            print(json.dumps(result and {**result, "base": load("base.json")}))


if __name__ == "__main__":
    main(*sys.argv[1:])
