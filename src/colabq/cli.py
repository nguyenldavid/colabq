"""The colabq command."""

import argparse
import contextlib
import importlib.util
import io
import json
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

from . import __version__, backends, colab, config, cost, hub, progress
from .directives import BadRequest
from .vm_runner import check_saved, size

SLURM = config.BACKEND == "slurm"
POLL = 1
REASONS = {
    "lost": "Colab took the machine away", "timeout": "reached its time limit",
    "killed": "killed on the machine, perhaps for using too much memory",
    "setup": "could not start; see its output", "cancelled": "cancelled",
}
STAGES = {
    "granted": "starting", "setup": "setting up", "collecting": "copying back",
    "stopping": "stopping the machine",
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


def how_far(record, stdout):
    """Describe how far a running job is.

    Args:
        record: The contents of its job.json.
        stdout: The path of its output.

    Returns:
        A short text, or "".
    """
    stage = record.get("stage")
    if stage in ("granted", "stopping"):
        return STAGES[stage]
    text, left = progress.latest(stdout)
    limit = record.get("started", 0) + record.get("minutes", 0) * 60
    if stage == "running" and left and time.time() + left > limit:
        text += ", may pass its time limit"
    return text or STAGES.get(stage, "")


def next_try(seen):
    """Return "next try in MM:SS" from the contents of watcher.json, or ""."""
    wait = seen.get("next_try", 0) - time.time()
    return f"next try in {progress.interval(wait)}" if wait > 0 else ""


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
    if not a.watch:
        return jobs_now()[0]
    if SLURM:
        print("--watch works with the local queue only; try: watch squeue", file=sys.stderr)
        return 1
    if not sys.stdout.isatty():
        print("--watch needs a terminal", file=sys.stderr)
        return 1
    rounds = 0
    try:
        while True:
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                code, more = jobs_now(wake=rounds % 30 == 0)
            screen = text.getvalue().replace("\n", "\x1b[K\n")
            print(f"\x1b[H{screen}\x1b[J", end="", flush=True)
            if not more:
                return code
            rounds += 1
            time.sleep(2 * POLL)
    except KeyboardInterrupt:
        print()
        return 0


def jobs_now(wake=True):
    """Print the jobs that are waiting or running.

    Args:
        wake: Whether to restart the watcher if there are any.

    Returns:
        A tuple of the exit code and whether there are any.
    """
    seen = notices()
    if SLURM:
        if time.time() - seen.get("updated", 0) > 600:
            print("The watcher is not running: sudo systemctl status colab-watcher")
        return subprocess.run(["squeue"]).returncode, True
    from .backends import local

    rows = []
    for j in local.jobs():
        if j["state"] in local.FINAL:
            continue
        since = clock(time.time() - j["started"]) if j.get("started") else "-"
        limit = clock(j["minutes"] * 60)
        far = ""
        if j["state"] == "RUNNING":
            far = how_far(config.read_json(config.JOBS / j["id"] / "job.json", {}), j["stdout"])
        rows.append((j["id"], j["name"][:24], j["state"], since, limit, far or "-", j["comment"]))
    if not rows:
        print("No jobs waiting or running.")
        return 0, False
    if wake and not local.watched():
        local.start_watcher()
    table(rows, ("ID", "NAME", "STATE", "TIME", "LIMIT", "PROGRESS", "NOTE"))
    if all(r[2] == "PENDING" for r in rows) and (soon := next_try(seen)):
        print(soon.capitalize())
    return 0, True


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
    if local.busy() and not local.watched():
        local.start_watcher()
    return 1 if missed else 0


def waiting(backend, job_id):
    """Describe a waiting job in one line that fits the terminal."""
    j = (backend.describe(job_id) or [{}])[0]
    since = f" for {progress.interval(time.time() - j['submitted'])}" if "submitted" in j else ""
    parts = (f"Waiting{since}", j.get("note"), next_try(config.read_json(config.WATCHER, {})))
    return " | ".join(filter(None, parts))[:shutil.get_terminal_size().columns - 1]


def logs(a):
    """Print a job's output, and keep printing with --follow.

    Of each progress bar only the last redraw is printed, except live on a terminal.
    """
    backend = backends.current()
    out = backend.about(a.id)["stdout"]
    if not out:
        print(f"No job {a.id}", file=sys.stderr)
        return 1
    offset = 0
    live = a.follow and sys.stdout.isatty()
    hint = False
    try:
        while True:
            state = backend.state(a.id)
            over = state not in ("PENDING", "RUNNING", "DEAD", "COMPLETING", None)
            if hint:
                print("\r\x1b[K", end="", file=sys.stderr, flush=True)
                hint = False
            if Path(out).exists():
                with open(out, "rb") as f:
                    f.seek(offset)
                    data = f.read()
                if a.follow and not live and not over:
                    data = data[:data.rfind(b"\n") + 1]
                if not live or not offset:
                    shown = progress.collapse(data, live)
                    if not live and sys.stdout.isatty() and shown[-1:] not in (b"", b"\n"):
                        shown += b"\n"
                else:
                    shown = data
                offset += len(data)
                sys.stdout.buffer.write(shown)
                sys.stdout.buffer.flush()
            elif not a.follow:
                print(f"No output yet: job {a.id} is {state}", file=sys.stderr)
            if over or not a.follow:
                return 0
            if live and state == "PENDING" and sys.stderr.isatty():
                print(waiting(backend, a.id), end="", file=sys.stderr, flush=True)
                hint = True
            time.sleep(POLL)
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


def changed(before, after):
    """Describe how a job changed Colab's own packages.

    Args:
        before: The software before the script ran, or None.
        after: The software when it ended, or None.

    Returns:
        A text such as "numpy 2.4.6 -> 1.26.4; 9 added", or "".
    """
    if not before or not after:
        return ""
    old, new = before["packages"], after["packages"]
    parts = [f"{k} {old[k]} -> {new.get(k, 'removed')}" for k in old if old[k] != new.get(k)]
    if len(parts) > 5:
        parts[5:] = [f"{len(parts) - 5} more"]
    added = len(new.keys() - old.keys())
    return "; ".join(filter(None, (", ".join(parts), added and f"{added} added")))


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
    running = j["state"] == "RUNNING" and record.get("minutes")
    lines = [
        ("Job", f"{j['id']} ({j['name']})"),
        ("State", j["state"] + (f": {note}" if note else "")),
        ("Progress", running and how_far(record, j["stdout"])),
        ("Time", running and f"{ran(record)} of {clock(record['minutes'] * 60)}"),
        ("Folder", j["folder"]),
        ("Output", j["stdout"]),
        ("Saved", ", ".join(dest for _, dest in record.get("buckets") or [])),
        ("Commit", commit and commit + (" with uncommitted changes" if record["changed"] else "")),
        ("Software", env and ", ".join(filter(None, (
            f"Python {env['python']}", env["cuda"] and f"CUDA {env['cuda']}",
            env["driver"] and f"driver {env['driver']}", f"{len(env['packages'])} packages",
        )))),
        ("Changed", changed(config.read_json(folder / "base-environment.json"), env)),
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


def saved(job_id):
    """Find what a job, or each task of an array, has uploaded with --save.

    Args:
        job_id: The job's or array's ID.

    Returns:
        A dict of job ID to a dict of folder name to bucket address.
    """
    if not re.fullmatch(r"\d+(_\d+)?", job_id):
        return {}
    found = {}
    folders = [config.JOBS / job_id, *config.JOBS.glob(f"{job_id}_*")]
    for folder in sorted(folders, key=lambda p: [int(x) for x in p.name.split("_")]):
        buckets = config.read_json(folder / "job.json", {}).get("buckets") or []
        names = [Path(src).name for src, _ in buckets]
        for (src, dest), name in zip(buckets, names, strict=True):
            if names.count(name) > 1:
                name = src.strip("/").replace("/", "-")
            found.setdefault(folder.name, {})[name] = dest
    return found


def download(hf, url, dest):
    """Download one --save folder from its bucket.

    Args:
        hf: The hf command.
        url: The bucket's address.
        dest: The folder to fill. Files in it that are not in the bucket stay.

    Returns:
        True if everything arrived.
    """
    sync = [hf, "buckets", "sync", url, str(dest)]
    plan = subprocess.run([*sync, "--dry-run"], stdout=subprocess.PIPE, text=True)
    if plan.returncode:
        print(f"Could not read {url}", file=sys.stderr)
        return False
    steps = [json.loads(x) for x in plan.stdout.splitlines() if x.startswith("{")]
    need = sum(s.get("size") or 0 for s in steps if s.get("action") == "download")
    dest.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest).free
    print(f"{url} to {dest}: {size(need)} to download, {size(free)} free", flush=True)
    if need > free:
        print("Not enough disk space. Nothing was downloaded.", file=sys.stderr)
        return False
    if subprocess.run(sync).returncode:
        print(f"Could not download {url}", file=sys.stderr)
        return False
    count, warnings = check_saved(dest)
    for text in warnings:
        print(text, file=sys.stderr)
    print(f"{count} files in {dest}" if count else f"Nothing has been saved to {url} yet")
    return bool(count) and not warnings


def fetch(a):
    """Download what a job uploaded with --save."""
    found = saved(a.id)
    if not found:
        print(f"Job {a.id} has uploaded nothing with #COLAB --save. Smaller files are copied "
              "back to its folder: see colabq show", file=sys.stderr)
        return 1
    if not (hf := hub.command()):
        print(f"This needs Hugging Face's hf command. Run:\n  {hub.INSTALL}", file=sys.stderr)
        return 1
    good = True
    for job_id, buckets in found.items():
        if a.folder:
            base = Path(a.folder) / job_id if len(found) > 1 else Path(a.folder)
        else:
            base = Path("colabq-saved") / job_id
        for name, url in buckets.items():
            good = download(hf, url, base / name) and good
    return 0 if good else 1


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
            time.sleep(POLL)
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
    q = add(status, "show waiting and running jobs, and how far they are")
    q.add_argument("-w", "--watch", action="store_true", help="keep it on screen until all end")
    q = add(logs, "print a job's output")
    q.add_argument("id")
    q.add_argument("-f", "--follow", action="store_true", help="keep printing until it ends")
    q = add(show, "show one job: its state, attempts, commit and software")
    q.add_argument("id")
    q = add(fetch, "download what a job uploaded with #COLAB --save")
    q.add_argument("id")
    q.add_argument("folder", nargs="?", help="where to (default colabq-saved/ID)")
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
