"""The colabq command."""

import argparse
import importlib.util
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import __version__, backends, colab, config, cost, hub
from .directives import BadRequest

SLURM = config.BACKEND == "slurm"
REASONS = {
    "lost": "Colab took the machine away", "timeout": "reached its time limit",
    "killed": "killed on the machine, perhaps for using too much memory",
    "setup": "could not start; see its output", "cancelled": "cancelled",
}
SUBMIT_HELP = """usage: colabq submit [options] SCRIPT [arguments]
       colabq submit [options] --wrap "COMMAND"

Queue a script. It runs when Colab has a machine free. The cost is shown first.

      --gpu a100,l4       GPUs to accept, in order: t4, l4, g4, a100 or h100
  -t, --time HH:MM:SS     longest run time (default 1 hour, at most 24)
  -J, --job-name NAME
  -o, --output FILE       %j is the job ID, %x the name (default slurm-%j.out)
  -a, --array 0-9%2       one job per number, at most 2 at once
  -d, --dependency afterok:ID, or singleton for one job of this name at a time
  -D, --chdir FOLDER      the project folder to copy (default: this one)
  -y, --yes               accept the cost without asking
      --parsable          print only the job ID
      --test-only         check the job and show what it would cost and copy

The same options work in the script as #SBATCH lines.
"""


def table(rows, head):
    """Print rows as aligned columns.

    Args:
        rows: The rows, each as long as `head`.
        head: The column titles.
    """
    rows = [[str(x) for x in r] for r in [head, *rows]]
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    for r in rows:
        print("  ".join(x.ljust(w) for x, w in zip(r, widths, strict=True)).rstrip())


def clock(seconds):
    """Return seconds as H:MM:SS."""
    h, rest = divmod(int(seconds), 3600)
    return f"{h}:{rest // 60:02}:{rest % 60:02}"


def notices():
    """Print the watcher's message and the balance.

    Returns:
        The contents of watcher.json.
    """
    s = config.read_json(config.WATCHER, {})
    if s.get("message"):
        print(s["message"])
    if s.get("balance") is not None:
        print(f"Balance: {s['balance']:.1f} compute units")
        hourly = sum(cost.rate(m["gpu"], m["high_mem"]) or 0 for m in cost.machines())
        if hourly:
            print(f"In use: {hourly:g} per hour; the balance lasts about "
                  f"{s['balance'] / hourly:.0f} hours at this rate (estimate)")
    return s


def reason(record, note=""):
    """Explain why a job ended as it did.

    Args:
        record: The contents of its job.json.
        note: What to return if the record does not say.

    Returns:
        A short text, or "".
    """
    why = (record.get("result") or {}).get("why") or record.get("why") or note
    return REASONS.get(why, why)


def ran(record):
    """Return how long the last script ran, as H:MM:SS, or "-"."""
    if not record.get("started"):
        return "-"
    return clock(record.get("ended", time.time()) - record["started"])


def submit(argv):
    """Queue a script.

    Args:
        argv: sbatch-style arguments.

    Returns:
        The exit code.
    """
    if "-h" in argv[:1] or "--help" in argv[:1]:
        print(SUBMIT_HELP, end="")
        return 0
    if SLURM:
        os.execvp("sbatch", ["sbatch", *argv])
    from .backends import local

    text = None
    if not argv and not sys.stdin.isatty():
        text = sys.stdin.read()
    job_id = local.submit(argv, text)
    if job_id is None:
        return 1
    if not job_id:
        return 0
    print(job_id if "--parsable" in argv else f"Submitted job {job_id}")
    return 0


def status(a):
    """Show waiting and running jobs, and restart the watcher if needed."""
    seen = notices()
    if SLURM:
        if time.time() - seen.get("updated", 0) > 600:
            print("The watcher is not running: sudo systemctl status colab-watcher")
        return subprocess.run(["squeue"]).returncode
    from .backends import local

    rows = []
    for j in local.jobs():
        if j["state"] in local.FINAL:
            continue
        since = clock(time.time() - j["started"]) if j.get("started") else "-"
        limit = clock(j["minutes"] * 60)
        rows.append((j["id"], j["name"][:24], j["state"], since, limit, j["comment"]))
    if rows:
        local.start_watcher()
        table(rows, ("ID", "NAME", "STATE", "TIME", "LIMIT", "NOTE"))
    else:
        print("No jobs waiting or running.")
    return 0


def cancel(a):
    """Stop jobs."""
    if SLURM:
        return subprocess.run(["scancel", *a.ids]).returncode
    from .backends import local

    missed = 0
    for i in a.ids:
        hit = local.cancel(i)
        missed += not hit
        print(f"Cancelled {', '.join(hit)}" if hit else f"No waiting or running job {i}")
    if local.busy():
        local.start_watcher()
    return 1 if missed else 0


def logs(a):
    """Print a job's output, and keep printing with --follow."""
    backend = backends.current()
    out = backend.about(a.id)["stdout"]
    if not out:
        print(f"No job {a.id}", file=sys.stderr)
        return 1
    offset = 0
    try:
        while True:
            over = backend.state(a.id) not in ("PENDING", "RUNNING", "DEAD", "COMPLETING", None)
            if Path(out).exists():
                with open(out, "rb") as f:
                    f.seek(offset)
                    data = f.read()
                offset += len(data)
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
            elif not a.follow:
                print(f"No output yet: job {a.id} is {backend.state(a.id)}", file=sys.stderr)
            if over or not a.follow:
                return 0
            time.sleep(1)
    except KeyboardInterrupt:
        return 130


def slurm_history():
    """Yield finished jobs from Slurm's completion log.

    A job that was put back in the queue is logged as pending, and left out here.
    """
    log = Path("/var/log/slurm/jobcomp.log")
    for line in log.read_text().splitlines() if log.exists() else []:
        f = dict(re.findall(r"(\w+)=(\S*)", line))
        if f["JobState"] == "PENDING":
            continue
        yield {
            "id": f["JobId"], "name": f["Name"], "state": f["JobState"],
            "code": f.get("ExitCode", ""), "ended": f["EndTime"].replace("T", " "),
            "note": "",
        }


def history(a):
    """Show finished jobs with what they used."""
    if SLURM:
        found = slurm_history()
    else:
        from .backends import local

        found = local.history()
    rows = []
    for j in list(found)[-a.n:]:
        s = config.read_json(config.JOBS / j["id"] / "job.json", {})
        had = cost.attempts(s)
        units = [a["units"] for a in had]
        ended = j["ended"]
        if isinstance(ended, float):
            ended = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ended))
        rows.append((
            j["id"], j["name"][:24], j["state"], j["code"], s.get("gpu", "-"),
            ran(s), f"{sum(a['minutes_billed'] for a in had):.0f}m" if had else "-",
            f"{sum(units):.2f}" if had and None not in units else "-", ended,
            j["note"] if j["state"] == "CANCELLED" else reason(s, j["note"]),
        ))
    table(rows, ("ID", "NAME", "STATE", "EXIT", "GPU", "RAN", "BILLED", "UNITS~", "ENDED",
                 "REASON"))
    return 0


def show(a):
    """Show everything recorded about a job."""
    found = backends.current().describe(a.id)
    if not found and SLURM:
        record = config.read_json(config.JOBS / a.id / "job.json", {})
        found = [
            {**j, "folder": record.get("workdir"), "stdout": record.get("stdout")}
            for j in slurm_history() if j["id"] == a.id
        ][-1:]
    if not found:
        print(f"No job {a.id}", file=sys.stderr)
        return 1
    for i, j in enumerate(found):
        if i:
            print()
        describe(j)
    return 0


def describe(j):
    """Print one job.

    Args:
        j: The job, as from a backend's `describe`.
    """
    folder = config.JOBS / j["id"]
    record = config.read_json(folder / "job.json", {})
    own_note = j["state"] in ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "CANCELLED")
    note = j["note"] if own_note else reason(record, j["note"])
    env = config.read_json(folder / "environment.json")
    commit = record.get("commit")
    lines = [
        ("Job", f"{j['id']} ({j['name']})"),
        ("State", j["state"] + (f": {note}" if note else "")),
        ("Folder", j["folder"]),
        ("Output", j["stdout"]),
        ("Commit", commit and commit + (" with uncommitted changes" if record["changed"] else "")),
        ("Software", env and ", ".join(filter(None, (
            f"Python {env['python']}", env["cuda"] and f"CUDA {env['cuda']}",
            env["driver"] and f"driver {env['driver']}", f"{len(env['packages'])} packages",
        )))),
        ("Full list", env and folder / "environment.json"),
    ]
    for name, value in lines:
        if value:
            print(f"{name + ':':<10} {value}")
    had = cost.attempts(record)
    if had:
        print()
        table([(
            n, a["gpu"], time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(a["granted"])), ran(a),
            f"{a['minutes_billed']:.0f}m", "-" if a["units"] is None else f"{a['units']:.2f}",
            reason(a),
        ) for n, a in enumerate(had, 1)],
            ("ATTEMPT", "GPU", "GRANTED", "RAN", "BILLED", "UNITS~", "ENDED BY"))


def shell_job(script, a, log):
    """Queue the job behind an interactive shell.

    Args:
        script: The text of its job script.
        a: The arguments of `colabq shell`.
        log: The folder for its output.

    Returns:
        The job's ID, or None if it was not accepted.
    """
    if not SLURM:
        from .backends import local

        flags = ["--job-name=colab-shell", f"--time={a.time}", f"--output={log}/%j.out"]
        return local.submit([*flags, *(["--yes"] if a.yes else [])], script)
    with tempfile.NamedTemporaryFile("w", suffix=".sh") as f:
        f.write(script)
        f.flush()
        r = subprocess.run(
            ["sbatch", "--parsable", "--job-name=colab-shell", f"--time={a.time}",
             f"--output={log}/%j.out", f.name],
            stdout=subprocess.PIPE, text=True,
            env={**os.environ, **({"COLAB_APPROVE": "1"} if a.yes else {})},
        )
    return r.stdout.strip() if r.returncode == 0 else None


def shell(a):
    """Wait for a machine, open a shell on it, and stop it afterwards."""
    backend = backends.current()
    script = f"#!/bin/bash\n#COLAB --interactive\n#COLAB --gpu {a.gpu.lower().removesuffix(':1')}\n"
    if a.high_mem:
        script += "#COLAB --high-mem\n"
    log = config.private_dir(config.STATE / "shells")
    job_id = shell_job(script, a, log)
    if not job_id:
        return 1
    ready = config.JOBS / job_id / "ready"
    for s in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(s, signal.default_int_handler)
    try:
        print(f"Job {job_id} is waiting for a machine. Ctrl-C cancels it.")
        while not ready.exists():
            state = backend.state(job_id)
            if state not in (None, "PENDING", "RUNNING", "CONFIGURING"):
                print(f"Job {job_id} ended: {state}. See {log}/{job_id}.out")
                return 1
            time.sleep(1)
        name = config.read_json(config.JOBS / job_id / "job.json")["session"]
        print("Connected. Leaving the shell stops the machine.")
        print(f"Your files are here: cd {config.REMOTE}/job/{Path.cwd().name}")
        subprocess.run(
            colab.ssh_argv(name),
            env={**colab.environ(), "TERM": os.environ.get("TERM", "xterm")},
        )
    except KeyboardInterrupt:
        print()
    finally:
        for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            signal.signal(s, signal.SIG_IGN)
        backend.cancel(job_id)
        print("Changed files are being copied back, then the machine stops.")
    return 0


def login(a):
    """Sign in to Colab, then to Hugging Face in the browser if wanted."""
    if not a.hf_only:
        how = "file" if a.file_keyring else "adc" if a.adc else None
        if how == "file" and not importlib.util.find_spec("keyrings.alt"):
            print("This needs one more package. Run:\n  uv tool install --force "
                  "'colabq[server] @ git+https://github.com/nguyenldavid/colabq'", file=sys.stderr)
            return 1
        before = config.read_json(config.SETTINGS, {})
        if how:
            config.write_json(config.SETTINGS,
                              {**before, "auth": how})
        subprocess.run([*colab.base(), "usage"], env=colab.environ())
        found = colab.usage()
        if not found:
            print("\nSign-in did not finish. Run colabq login again.", file=sys.stderr)
            if colab.auth() == "keyring" and platform.system() == "Linux":
                print("On a machine without a desktop, use: colabq login --file-keyring",
                      file=sys.stderr)
            if how:
                config.write_json(config.SETTINGS, before)
            return 1
        print(f"\nColab works. Balance: {found['balance']:.1f} compute units")
        colab.ssh_key()
        if hub.token() or not sys.stdin.isatty():
            return 0
        answer = input("Sign in to Hugging Face too, for private data and --save? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            return 0
    if not hub.login():
        print("\nHugging Face sign-in did not finish. Run: colabq login --hf-only", file=sys.stderr)
        return 1
    print("Hugging Face works. Your scripts on Colab can use this sign-in as HF_TOKEN.")
    return 0


def doctor(a):
    """Check each thing a job needs. Asks Colab for nothing but your balance."""
    ok = True

    def line(good, text, fix=""):
        nonlocal ok
        ok = ok and good is not False
        print(f"{ {True: 'ok  ', False: 'FAIL', None: '-   '}[good]} {text}" + (
            f"\n       {fix}" if fix and not good else ""))

    line(True, f"colabq {__version__}, Python {platform.python_version()}, {config.BACKEND} queue")
    line(platform.system() in ("Darwin", "Linux"), f"System: {platform.system()}",
         "The Colab CLI supports macOS and Linux only")
    line(bool(shutil.which("ssh") and shutil.which("ssh-keygen")), "ssh and ssh-keygen",
         "Install the OpenSSH client")
    found = colab.usage()
    line(bool(found), "Signed in to Colab", "Run: colabq login")
    if found:
        line(found["balance"] > 0, f"Balance: {found['balance']:.1f} compute units",
             "Colab allows SSH, which colabq needs, only with a positive balance")
        line(None, f"Machines running on your account now: {found['machines']}")
    line(True if hub.token() else None, "Signed in to Hugging Face",
         "Optional: colabq login --hf-only")
    seen = config.read_json(config.WATCHER, {})
    if seen.get("message"):
        line(None, f"Queue: {seen['message']}")
    line(None, f"State: {config.STATE}")
    return 0 if ok else 1


def parser():
    """Build the parser for every command but submit, which reads sbatch's options."""
    p = argparse.ArgumentParser(prog="colabq", description="A job queue for Colab GPUs.")
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(run, text):
        q = commands.add_parser(run.__name__, help=text, description=text)
        q.set_defaults(run=run)
        return q

    q = add(login, "sign in to Colab, and optionally Hugging Face")
    q.add_argument("--hf-only", action="store_true", help="only sign in to Hugging Face")
    how = q.add_mutually_exclusive_group()
    how.add_argument("--file-keyring", action="store_true",
                     help="keep the sign-in in a file, for servers without a desktop")
    how.add_argument("--adc", action="store_true",
                     help="use `gcloud auth application-default login`")
    commands.add_parser("submit", help="queue a script (see colabq submit --help)")
    add(status, "show waiting and running jobs")
    q = add(logs, "print a job's output")
    q.add_argument("id")
    q.add_argument("-f", "--follow", action="store_true", help="keep printing until it ends")
    q = add(show, "show one job: its state, attempts, commit and software")
    q.add_argument("id")
    q = add(cancel, "stop jobs; results so far are copied back")
    q.add_argument("ids", nargs="+", metavar="id")
    q = add(history, "show finished jobs and estimated units")
    q.add_argument("-n", type=int, default=40, help="how many (default 40)")
    q = add(shell, "open a shell on a Colab machine")
    q.add_argument("--gpu", "--gpus", default="t4", help="types to accept, in order: a100,l4")
    q.add_argument("--time", default="1:00:00", help="longest time (default 1 hour)")
    q.add_argument("--high-mem", action="store_true", help="the larger-memory machine")
    q.add_argument("-y", "--yes", action="store_true", help="accept the cost without asking")
    add(doctor, "check that everything jobs need is in place")
    return p


def main():
    """Run the command line.

    Returns:
        The exit code.
    """
    try:
        if sys.argv[1:2] == ["submit"]:
            return submit(sys.argv[2:])
        a = parser().parse_args()
        return a.run(a)
    except (BadRequest, OSError, ValueError) as e:
        print(f"colabq: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
