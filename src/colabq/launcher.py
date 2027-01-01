"""Run one job on the Colab machine the watcher got for it.

Slurm starts this in place of the job script; without Slurm the watcher starts
it with `--local ID`. `--recover ID` finishes a job whose launcher died, for
example after a reboot.
"""

import contextlib
import fcntl
import json
import os
import select
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from . import backends, colab, config, hub, notify, progress, sync
from .directives import MAX_FILE, BadRequest, expand, parse_script
from .vm_runner import MORE, Meter, add_file

SYNC_EVERY = float(os.environ.get("COLABQ_SYNC_EVERY", "180"))
CANCEL_WAIT = 480
WAIT = float(os.environ.get("COLABQ_WAIT", "1"))
POLL = 1
GATHER = 0.05
CHECK_EVERY = 60
LONGEST_SESSION = 24 * 3600
SURELY_OVER = 25 * 3600
HERE = Path(__file__).resolve().parent
HEADER_LINES = 2
unfinished = False

KEEP_LOCAL = ("SLURM_CONF", "SLURM_SCRIPT")


class Lost(Exception):
    """The Colab machine is gone."""


class Cancelled(Exception):
    """The job was cancelled while it was being set up."""


def say(text):
    """Write a line of colabq's own to the job's output, below an unfinished bar."""
    global unfinished
    print(f"{chr(10) if unfinished else ''}[colab] {text}", flush=True)
    unfinished = False


def show(label, measure, total=None):
    """Draw progress in the job's output while a block runs.

    Args:
        label: What is being done.
        measure: Returns the bytes so far.
        total: Bytes in all, if known.

    Returns:
        A context manager.
    """
    def write(text):
        print(text, end="", flush=True)

    return progress.shown(Meter(write, label, measure, total))


def remote_env(env, workdir, names=()):
    """Choose the environment variables that are sent.

    Args:
        env: The environment here.
        workdir: The job's folder on the machine.
        names: The variables named with #COLAB --env.

    Returns:
        Slurm's variables and the named ones. Nothing else leaves this computer.
    """
    return {
        k: v
        for k, v in env.items()
        if k in names or (k.startswith("SLURM_") and not k.startswith(KEEP_LOCAL))
    } | {"SLURM_SUBMIT_DIR": workdir, "SLURM_JOB_GPUS": "0", "SLURM_GPUS_ON_NODE": "1"}


def revision(folder):
    """Look up the git commit a folder is at.

    Args:
        folder: The project folder.

    Returns:
        A dict with "commit", and "changed" if tracked files differ from it. Empty if
        the folder is not in a git repository.
    """
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=folder, capture_output=True, text=True, timeout=30, check=True
        ).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "changed": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.SubprocessError):
        return {}


class Job:
    """One job and its Colab machine.

    Attributes:
        id: The job's ID.
        dir: Where this job's records are kept.
        state: The contents of job.json, or None if no machine was granted.
        cancelled: Whether the job has been told to stop.
        child: The connection now following the output, if any.
    """

    def __init__(self, job_id):
        """Load a job's records.

        Args:
            job_id: The job's ID.
        """
        self.id = str(job_id)
        self.dir = config.JOBS / self.id
        self.state = config.read_json(self.dir / "job.json")
        self.cancelled = False
        self.child = None
        if self.state:
            self.name = self.state["session"]
            root = config.REMOTE.replace("{session}", self.name)
            self.box = f"{root}/_colabq"
            self.runner = f"python3 {self.box}/vm_runner.py"

    def save(self, **changes):
        """Update job.json.

        Args:
            **changes: The fields to set.
        """
        self.state.update(changes)
        config.write_json(self.dir / "job.json", self.state)

    def ssh(self, command, tries=8, again=None, **kw):
        """Run a command on the machine, riding out dropped connections.

        Args:
            command: The shell command.
            tries: How often to try.
            again: Called before each further try.
            **kw: Passed to `colab.ssh`. With stoppable=False the command also runs
                after the job is cancelled.

        Returns:
            The CompletedProcess of the attempt that worked.

        Raises:
            Cancelled: The job was cancelled.
            Lost: The machine is gone.
            RuntimeError: Every attempt failed.
        """
        gone = 0
        for attempt in range(tries):
            if self.cancelled and kw.get("stoppable", True):
                raise Cancelled
            if attempt and again:
                again()
            args = {k: v for k, v in kw.items() if k != "stoppable"}
            if hasattr(args.get("stdin"), "seek"):
                args["stdin"].seek(0)
            if hasattr(args.get("stdout"), "seek"):
                args["stdout"].seek(0)
                args["stdout"].truncate()
            r = colab.ssh(self.name, command, **args)
            if r.returncode == 0:
                self.save(seen=time.time())
                return r
            err = (r.stderr or b"").decode(errors="replace").strip()
            self.note(f"ssh exit {r.returncode}: {err[-400:]}")
            if colab.alive(self.name) is False:
                gone += 1
                if gone >= 2:
                    raise Lost
            time.sleep(min(5 * 2**attempt, 60) * WAIT)
        raise RuntimeError(f"could not reach the Colab machine: {err[-300:]}")

    def notify(self, state, note=""):
        """Tell the user's notify_cmd about this job. Not for shells, which are watched."""
        if not self.state.get("interactive"):
            name = self.state.get("job_name") or os.environ.get("SLURM_JOB_NAME")
            notify.send(self.id, name, state, note, self.state.get("stdout"))

    def note(self, text):
        """Write a line to this job's launcher.log."""
        with (self.dir / "launcher.log").open("a") as f:
            f.write(f"{time.strftime('%F %T')} {text}\n")

    def start(self, script, args):
        """Copy everything to the machine and start the script.

        Args:
            script: The text of the job script.
            args: The script's arguments.
        """
        if not script.startswith("#!"):
            script = "#!/bin/bash\n" + script
        opts = parse_script(script)
        workdir = os.environ.get("SLURM_JOB_WORK_DIR") or str(Path.cwd())
        root = self.box.removesuffix("/_colabq")
        remote = f"{root}/job/{Path(workdir).name or 'job'}"
        env = dict(os.environ)
        job = {
            "workdir": remote,
            "ignore": sync.patterns(workdir),
            "max_file": opts["max_file"],
            "large": MAX_FILE,
            "limit": self.state["minutes"] * 60,
            "args": args,
            "pip": opts["pip"],
            "data": opts["data"],
            "save": [[src, expand(dest, env)] for src, dest in opts["save"]],
            "restore": any(a.get("started") for a in self.state.get("attempts", [])),
            "interactive": opts["interactive"],
            "env": remote_env(env, remote, opts["env"]),
            "release_after": config.setting("release_minutes", 60) * 60,
            "want": {
                "cpus": int(env.get("SLURM_CPUS_PER_TASK") or 0),
                "mem_gb": int(env.get("SLURM_MEM_PER_NODE") or 0) / 1024,
            },
        }
        for name in opts["env"]:
            if name not in env:
                say(f"Warning: #COLAB --env {name}: that variable is not set")
        self.save(workdir=workdir, stage="setup", job_name=env.get("SLURM_JOB_NAME"),
                  interactive=opts["interactive"], buckets=job["save"],
                  large=opts["max_file"] > MAX_FILE, **revision(workdir))
        say(f"Got {self.state['gpu']}. Copying {workdir}")

        with tempfile.TemporaryFile() as f:
            with tarfile.open(fileobj=f, mode="w:gz") as tar:
                add_file(tar, "vm_runner.py", (HERE / "vm_runner.py").read_bytes())
                add_file(tar, "bin/srun", (HERE / "srun").read_bytes(), 0o755)
                add_file(tar, "job.json", json.dumps(job).encode())
                add_file(tar, "script", script.encode(errors="surrogateescape"), 0o700)
                if token := hub.token():
                    add_file(tar, "hf_token", token.encode())
            self.ssh(
                f"umask 077; mkdir -p {self.box} && tar xzf - --no-same-owner -C {self.box}",
                stdin=f,
            )
        quoted = shlex.quote(remote)
        with tempfile.TemporaryFile(dir=self.dir) as f:
            known = sync.push(workdir, f, say)
            config.write_json(self.dir / "known.json", known)
            with show("Uploading", lambda: os.lseek(f.fileno(), 0, os.SEEK_CUR), f.tell()):
                self.ssh(
                    f"mkdir -p {quoted} && tar xzf - --no-same-owner -C {quoted}"
                    f" && {self.runner} baseline",
                    stdin=f,
                    timeout=1800,
                )
        self.run_cell()
        self.ssh(f"{self.runner} wait-started", again=self.run_cell)
        self.save(stage="running", started=time.time())
        (self.dir / "ready").touch()
        self.notify("RUNNING", f"on Colab {self.state['gpu']}")

    def run_cell(self):
        """Start the job in a notebook cell, which runs until the script ends.

        The cell carries on if this connection drops. A shell gets a cell that
        ends at once, so Colab's idle timeout applies to it as usual. Safe to
        repeat if the connection dropped too early: the runner starts only once.
        """
        code = self.dir / "cell.py"
        code.write_text(
            "import subprocess, sys\n"
            f"p = subprocess.Popen([sys.executable, {self.box + '/vm_runner.py'!r}, 'run'],\n"
            "    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,\n"
            "    stderr=subprocess.DEVNULL, start_new_session=True)\n"
            + ("" if self.state.get("interactive") else "p.wait()\n")
        )
        with (self.dir / "launcher.log").open("ab") as log:
            subprocess.Popen(
                [*colab.base(), "exec", "-s", self.name, "--timeout", "0", "-f", str(code)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                env=colab.environ(), start_new_session=True,
            )

    def follow(self, seconds):
        """Copy new output to ours.

        Args:
            seconds: How long to stay connected.

        Returns:
            True once the job is over.

        Raises:
            Lost: The machine is gone.
        """
        global unfinished
        argv = colab.ssh_argv(
            self.name, f"{self.runner} follow {self.state['offset']} {seconds}"
        )
        stop_at = time.time() + seconds + 60
        with (self.dir / "launcher.log").open("ab") as err:
            self.child = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=err, env=colab.environ(),
            )
            out = self.child.stdout
            os.set_blocking(out.fileno(), False)
            while True:
                chunk = out.read(65536)
                if chunk:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                    unfinished = not chunk.endswith(b"\n")
                    self.save(offset=self.state["offset"] + len(chunk))
                elif chunk == b"":
                    break
                elif time.time() > stop_at:
                    self.child.kill()
                    break
                else:
                    select.select([out], [], [], max(0, stop_at - time.time()) + 0.1)
                    time.sleep(GATHER)
            code = self.child.wait()
            self.child = None
        if code not in (0, MORE):
            if self.cancelled:
                return False
            self.note(f"follow exit {code}")
            if colab.alive(self.name) is False and colab.alive(self.name) is False:
                raise Lost
            time.sleep(5 * WAIT)
        else:
            self.save(seen=time.time())
        return code == 0

    def copy_back(self, tries=8, visible=False, large=False):
        """Fetch the files that changed on the machine.

        Args:
            tries: How often to try.
            visible: Whether to draw progress. Not while the script writes output too.
            large: Whether to fetch large files too, once the script has ended.
        """
        known = config.read_json(self.dir / "known.json", {})
        command = f"pack {self.state.get('pack') or '-'}{' large' if large else ''}"
        with tempfile.NamedTemporaryFile(dir=self.dir) as f:
            what = "Copying large files back" if large else "Copying back"
            drawn = show(what, lambda: os.fstat(f.fileno()).st_size)
            with drawn if visible else contextlib.nullcontext():
                self.ssh(
                    f"{self.runner} {command}",
                    stdout=f, tries=tries, timeout=3600 if large else 1800, stoppable=False,
                )
            f.flush()
            pack = sync.pull(f.name, self.state["workdir"], known, self.id, say)
        config.write_json(self.dir / "known.json", known)
        self.save(pack=pack)

    def wait(self):
        """Follow the job to its end, copying files back as it goes."""
        give_up = self.state["started"] + self.state["minutes"] * 60 + (
            config.OVERHEAD_MIN * 60
        )
        told = False
        checked = time.time()
        while True:
            if self.cancelled and not told:
                say("Cancelling; copying results back first")
                give_up = min(give_up, time.time() + CANCEL_WAIT)
                self.ssh(f"{self.runner} cancel", stoppable=False)
                told = True
            if self.state.get("interactive") and not self.cancelled:
                time.sleep(POLL)
                if time.time() - checked > CHECK_EVERY:
                    checked = time.time()
                    if colab.alive(self.name) is False and colab.alive(self.name) is False:
                        raise Lost
                if time.time() < give_up - config.OVERHEAD_MIN * 60:
                    continue
            if self.follow(SYNC_EVERY):
                return
            if time.time() > give_up:
                say("The machine did not finish in time; stopping it")
                return
            if not self.cancelled:
                try:
                    self.copy_back(tries=1)
                except (RuntimeError, OSError, sync.SyncError) as e:
                    self.note(f"copy back: {e}")

    def finish(self):
        """Collect the results.

        Returns:
            The job's exit code. Zero becomes 1 if results could not be saved.
        """
        self.save(stage="collecting")
        with tempfile.TemporaryFile() as f:
            self.ssh(f"{self.runner} result", stdout=f, stoppable=False)
            f.seek(0)
            result = json.loads(f.read()) or {"code": 1, "why": "unknown", "saved": False}
        if found := result.pop("environment", None):
            config.write_json(self.dir / "environment.json", found)
        if found := result.pop("base", None):
            config.write_json(self.dir / "base-environment.json", found)
            config.write_json(config.STATE / "base-env" / f"{self.state['gpu']}.json", found)
        self.save(result=result)
        try:
            self.copy_back(visible=True)
            if self.state.get("large"):
                self.copy_back(tries=3, visible=True, large=True)
        except (RuntimeError, OSError, sync.SyncError, tarfile.TarError) as e:
            say(f"Could not copy results back: {e}")
            result["code"] = result["code"] or 1
        if result["why"] == "timeout":
            say(f"Reached the time limit of {self.state['minutes']} min")
            result["code"] = result["code"] or 1
        if not result["saved"]:
            say("The last --save upload failed")
            result["code"] = result["code"] or 1
        elif self.state.get("buckets"):
            say(f"To download what --save uploaded: colabq fetch {self.id}")
        self.save(result=result)
        return result["code"]

    def close(self):
        """Stop the machine. If that fails, the watcher keeps trying.

        Colab ends every session within a day. If it can't be asked about an older one,
        for example because the sign-in has expired, the machine is taken to be gone. It
        is not if Colab still lists it.
        """
        self.save(stage="stopping", ended=time.time())
        for _ in range(3):
            if colab.stop(self.name):
                self.save(stage="done", stopped=time.time())
                say("Colab machine stopped")
                return
            time.sleep(3 * WAIT)
        granted = self.state["granted"]
        if time.time() - granted > SURELY_OVER and colab.alive(self.name) is None:
            self.save(stage="done", stopped=granted + LONGEST_SESSION, assumed_gone=True)
            say("Could not ask Colab about the machine, but its session must have ended by now. "
                "To make sure, look at colab.research.google.com (Manage sessions)")
            return
        say("Could not confirm the Colab machine stopped; the watcher will retry")

    def requeue(self, what="lost its machine"):
        """Put the job back in the queue after Colab took its machine, or it never started.

        Only if retries are left, the old machine is confirmed gone, and the script
        cannot have ended by itself. After a long gap in contact it may have: the
        machine then released itself.

        Args:
            what: What happened, for the note next to the job.

        Returns:
            True if the job is waiting again.
        """
        s = self.state
        retry, most = len(s.get("attempts", [])) + 1, s.get("retries", 0)
        result = s.get("result") or {"code": 0, "why": None}
        out_of_time = "started" in s and s["ended"] - s["started"] >= s["minutes"] * 60
        if retry > most or self.cancelled or s["stage"] != "done" or s.get("assumed_gone"):
            return False
        if result["code"] or result["why"] or out_of_time:
            return False
        silent = s["ended"] - s.get("seen", s["granted"])
        if silent >= config.setting("release_minutes", 60) * 60:
            say("Not retried: the machine was out of reach for so long that the job may have ended")
            return False
        say(f"Waiting for another machine (retry {retry} of {most})")
        note = f"{what}; retry {retry} of {most}"
        if backends.current().requeue(self.id, note):
            self.notify("PENDING", note)
            return True
        say("Could not put the job back in the queue")
        return False

    def on_term(self, *_):
        """Handle SIGTERM: note the cancellation and drop the current connection."""
        self.cancelled = True
        if self.child:
            with contextlib.suppress(ProcessLookupError):
                self.child.terminate()


@contextlib.contextmanager
def locked(job):
    """Let only one process handle a job.

    Args:
        job: The job.

    Yields:
        True if this process has the job, False if another does.
    """
    with (job.dir / "lock").open("a+") as f:
        for _ in range(20):
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.1)
        else:
            yield False
            return
        f.truncate(0)
        f.write(str(os.getpid()))
        f.flush()
        yield True


def drive(job, begin=None):
    """Take a job to its end, and stop its machine whatever happens.

    Args:
        job: The job.
        begin: Called first to set the job up. None if it is already running.

    Returns:
        The exit code, or None if the job is back in the queue.
    """
    code, again = 1, None
    try:
        if begin:
            begin()
        job.wait()
        code = job.finish()
    except Lost:
        say("Colab took the machine away. Files copied or saved so far are kept.")
        again = "lost its machine"
        code = (job.state.get("result") or {}).get("code") or 1
        job.save(why="lost")
    except Cancelled:
        say("Cancelled during setup")
    except (BadRequest, sync.SyncError, RuntimeError) as e:
        say(f"Failed: {e}")
        code = 1
        if type(e) is RuntimeError and "started" not in job.state:
            again = "did not start"
        job.save(why=str(e)[:300])
    finally:
        job.close()
    return None if again and job.requeue(again) else code


def recover(job, cancel):
    """Finish a job whose launcher died.

    Args:
        job: The job.
        cancel: Whether the user has cancelled it.

    Returns:
        The exit code, or None if the job is back in the queue.
    """
    if job.state["stage"] in ("running", "collecting"):
        job.cancelled = job.cancelled or cancel
        say("The launcher stopped early; collecting this job's results")
        return drive(job)
    say("The launcher stopped before the script began")
    job.close()
    return 1


def main():
    """Run, or with --recover finish, the job named by the arguments.

    Returns:
        The exit code.
    """
    mode = sys.argv[1] if sys.argv[1] in ("--recover", "--local") else "slurm"
    job = Job(sys.argv[2] if mode != "slurm" else os.environ.get("SLURM_JOB_ID", "0"))
    signal.signal(signal.SIGTERM, job.on_term)
    if not job.state or (mode != "--recover" and job.state["stage"] != "granted"):
        say("No Colab machine was granted to this job. Don't release jobs by hand.")
        return 1
    with locked(job) as mine:
        if not mine:
            return 0 if mode == "--recover" else 1
        if mode == "--recover":
            code = recover(job, "--cancel" in sys.argv)
        elif mode == "--local":
            from .backends import local

            stored = local.QUEUE / f"{job.id.partition('_')[0]}.sh"
            script = stored.read_text(errors="surrogateescape")
            if local.cancelled(job.id):
                job.cancelled = True
            code = drive(job, lambda: job.start(script, local.read(job.id)["args"]))
        else:
            text = Path(sys.argv[1]).read_text(errors="surrogateescape")
            script = "".join(text.splitlines(keepends=True)[HEADER_LINES:])
            code = drive(job, lambda: job.start(script, sys.argv[2:]))
        if code is None:
            return 1
        from .backends import local

        why = (job.state.get("result") or {}).get("why") or job.state.get("why")
        if config.BACKEND == "local":
            local.finish(job.id, code, why, job.cancelled)
        job.notify(local.outcome(code, why, job.cancelled), why or f"exit code {code}")
        return code


if __name__ == "__main__":
    sys.exit(main())
