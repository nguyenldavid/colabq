"""Jobs wait in files on this computer. No Slurm and no root needed.

Each job is one JSON file under STATE/queue, next to a copy of its script.
The tasks of an array share one copy.
Reads the #SBATCH options that make sense for one GPU on one machine.
"""

import contextlib
import fcntl
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .. import config, cost, notify, preflight, sync
from ..directives import (
    MAX_FILE,
    BadRequest,
    array_tasks,
    expand,
    gpu_list,
    header,
    minutes,
    parse_script,
    sbatch_gpu,
)

QUEUE = config.STATE / "queue"
FINAL = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "PREEMPTED")
START_GRACE = max(5, 3 * float(os.environ.get("COLABQ_TICK", "10")))
MAX_ARRAY = 1000

SHORT = {
    "J": "job-name", "o": "output", "e": "error", "t": "time", "G": "gpus", "a": "array",
    "d": "dependency", "D": "chdir", "N": "nodes", "n": "ntasks", "p": "partition",
    "A": "account", "q": "qos", "c": "cpus-per-task", "C": "constraint", "y": "yes",
}
USED = {
    "job-name", "output", "error", "time", "gpu", "gpus", "gres", "gpus-per-node",
    "gpus-per-task", "array", "dependency", "chdir", "nodes", "ntasks", "wrap",
}
IGNORED = {
    "partition", "account", "qos", "cpus-per-task", "constraint", "mem", "mem-per-cpu",
    "mem-per-gpu", "cpus-per-gpu", "mail-type", "mail-user", "comment", "ntasks-per-node",
}
SIZE_NOTE = ("  Files over 100 MB are not copied back. "
             "For those, see #COLAB --save and --max-file.")
FLAGS = {"yes", "parsable", "no-requeue", "test-only"}
children = []
known = {}


@contextlib.contextmanager
def locked():
    """Hold the queue's lock, so that no other process changes a job."""
    config.private_dir(QUEUE)
    with open(QUEUE / ".lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def read(job_id):
    """Read a job.

    Args:
        job_id: The job's ID, such as "12" or "12_3".

    Returns:
        The job as a dict, or None if there is none.
    """
    if not re.fullmatch(r"\d+(_\d+)?", str(job_id)):
        return None
    return config.read_json(QUEUE / f"{job_id}.json")


def update(job_id, only_if=None, **changes):
    """Change a job.

    Args:
        job_id: The job's ID.
        only_if: The states it may be in. Any, by default.
        **changes: The fields to set.

    Returns:
        False if there is no such job or its state is another.
    """
    with locked():
        job = read(job_id)
        if not job or (only_if and job["state"] not in only_if):
            return False
        config.write_json(QUEUE / f"{job_id}.json", {**job, **changes})
        return True


def order(job):
    """Return the sort key that puts the oldest job first."""
    return [int(x) for x in job["id"].split("_")]


def jobs():
    """Return every job, oldest first.

    A file is read again only if it was replaced, so a long history costs little.
    """
    found = {}
    if QUEUE.is_dir():
        with os.scandir(QUEUE) as entries:
            for entry in entries:
                if not re.fullmatch(r"\d+(_\d+)?\.json", entry.name):
                    continue
                st = entry.stat()
                mark = (st.st_ino, st.st_mtime_ns)
                seen = known.get(entry.path)
                if not seen or seen[0] != mark:
                    seen = (mark, config.read_json(entry.path))
                found[entry.path] = seen
    known.clear()
    known.update(found)
    return sorted((job for _, job in found.values() if job), key=order)


def matching(job_id):
    """Return the job with this ID, or every task of the array, as a list."""
    job = read(job_id)
    return [job] if job else [j for j in jobs() if j["array_job"] == str(job_id)]


def parse(words, where):
    """Read sbatch-style options.

    Args:
        words: The arguments.
        where: Where they come from, for error messages.

    Returns:
        A tuple of the options, the remaining words and the names ignored.

    Raises:
        BadRequest: An option is not supported or has no value.
    """
    options, ignored = {}, []
    words = list(words)
    while words and words[0].startswith("-") and words[0] != "-":
        word = words.pop(0)
        if word == "--":
            break
        if word.startswith("--"):
            name, eq, value = word[2:].partition("=")
        else:
            name, value = SHORT.get(word[1], word[1]), word[2:].removeprefix("=")
            eq = value
        if name in FLAGS:
            options[name] = True
            continue
        if name not in USED | IGNORED:
            hint = " Use '#COLAB --env NAME' to send variables." if name == "export" else ""
            raise BadRequest(f"{where}: {word.split('=')[0]} is not supported.{hint}")
        if not eq:
            if not words:
                raise BadRequest(f"{where}: {word} needs a value")
            value = words.pop(0)
        if name in IGNORED:
            ignored.append(f"--{name}")
        else:
            options[name] = value
    return options, words, ignored


def script_options(text):
    """Read a script's #SBATCH lines.

    Args:
        text: The script.

    Returns:
        A tuple of the options and the names ignored.

    Raises:
        BadRequest: A line cannot be read.
    """
    options, ignored = {}, []
    for words in header(text, "#SBATCH"):
        found, rest, skipped = parse(words, "#SBATCH")
        if rest:
            raise BadRequest(f"cannot read: #SBATCH {' '.join(words)}")
        options.update(found)
        ignored += skipped
    return options, ignored


def dependencies(value):
    """Read a --dependency value.

    Args:
        value: For example "afterok:12,afterany:13:14" or "singleton", or None.

    Returns:
        A list of [kind, [job IDs]].

    Raises:
        BadRequest: The value cannot be read or names an unknown job.
    """
    found = []
    for part in (value or "").split(","):
        if not part:
            continue
        if part == "singleton":
            found.append([part, []])
            continue
        kind, *ids = part.split(":")
        if kind not in ("afterok", "afterany", "afternotok") or not ids:
            raise BadRequest(f"--dependency={value}: use afterok, afterany or "
                             "afternotok:ID, or singleton")
        for i in ids:
            if not matching(i):
                raise BadRequest(f"--dependency: there is no job {i}")
        found.append([kind, ids])
    return found


def check_folder(folder):
    """Refuse folders that are too broad to copy.

    Args:
        folder: The project folder, resolved.

    Raises:
        BadRequest: It is the root, your home folder or a folder above it.
    """
    if folder == Path("/") or config.HOME.resolve().is_relative_to(folder):
        raise BadRequest(
            f"submit from a project folder, not from {folder}: the whole folder is copied to Colab"
        )


def preview(folder):
    """Print which files a job would take along.

    Args:
        folder: The project folder.

    Raises:
        BadRequest: The folder is over the size limit.
    """
    try:
        files, left_out = sync.select(folder)
    except sync.SyncError as e:
        raise BadRequest(str(e)) from None
    total = sum(size for size, _ in files.values())
    print(f"Would copy {len(files)} files ({total / 1e6:.1f} MB) from {folder}")
    for why, rel in left_out:
        print(f"Would not copy, {why}: {rel}")
    print("Nothing was submitted.")


def submit(argv, text=None):
    """Queue a job.

    Args:
        argv: sbatch-style arguments.
        text: The script, if it does not come from a file.

    Returns:
        The job's ID, None if the cost was not accepted, or "" with --test-only.

    Raises:
        BadRequest: The job cannot run on Colab.
        OSError: The script cannot be read.
    """
    options, rest, ignored = parse(argv, "colabq submit")
    args, name = rest[1:], None
    if text is None and "wrap" in options:
        text, args, name = f"#!/bin/sh\n{options['wrap']}\n", rest, "wrap"
    elif text is None and rest:
        p = Path(rest[0])
        text, name = p.read_text(errors="surrogateescape"), p.name
    elif text is None:
        raise BadRequest("give a script, for example: colabq submit job.sh")
    in_script, more = script_options(text)
    options = {**in_script, **options}
    ignored += more

    for key in ("nodes", "ntasks"):
        if options.get(key, "1") != "1":
            raise BadRequest(f"--{key}={options[key]}: a job gets one task on one Colab machine")
    colab_opts = parse_script(text)
    one = sbatch_gpu(options)
    if options.get("gpu"):
        gpus = gpu_list(options["gpu"])
    else:
        gpus = colab_opts["gpus"] or ([one] if one else [])
    cost.check_gpus(gpus)
    mins = minutes(options.get("time"))
    if mins > 1440:
        raise BadRequest("Colab sessions last 24 hours at most")
    folder = Path(options.get("chdir", ".")).resolve()
    if not folder.is_dir():
        raise BadRequest(f"no such folder: {folder}")
    check_folder(folder)
    env = {}
    for var in colab_opts["env"]:
        if var not in os.environ:
            raise BadRequest(f"#COLAB --env {var}: that variable is not set here")
        env[var] = os.environ[var]
    tasks = array_tasks(options["array"]) if options.get("array") else [None]
    if len(tasks) > MAX_ARRAY:
        raise BadRequest(f"an array can have {MAX_ARRAY} tasks at most")
    depends = dependencies(options.get("dependency"))

    if ignored:
        print(f"Ignored here: {', '.join(dict.fromkeys(ignored))}", file=sys.stderr)
    if options.get("error"):
        print(cost.ERROR_NOTE, file=sys.stderr)
    request = (gpus, mins, colab_opts["high_mem"], len(tasks), colab_opts["retries"])
    limited = colab_opts["max_file"] <= MAX_FILE
    note = [SIZE_NOTE] if limited and not colab_opts["save"] else []
    note = "\n".join(note + [f"  {x}" for x in preflight.check(text, colab_opts, folder)])
    if options.get("test-only"):
        print("\n".join(filter(None, (cost.summary(*request), note))))
        preview(folder)
        return ""
    if not cost.approve(request, options.get("yes"), note):
        return None

    with locked():
        counter = QUEUE / "next-id"
        base = int(counter.read_text()) if counter.exists() else 1
        config.write_secret(counter, str(base + 1))
        config.write_secret(QUEUE / f"{base}.sh", text)
        limit = (options.get("array") or "").partition("%")[2]
        for task in tasks:
            job_id = str(base) if task is None else f"{base}_{task}"
            job = {
                "id": job_id, "name": options.get("job-name") or name or "job",
                "state": "PENDING", "comment": "waiting for a Colab machine",
                "gpus": gpus, "minutes": mins, "high_mem": colab_opts["high_mem"],
                "retries": colab_opts["retries"], "restarts": 0,
                "workdir": str(folder), "args": args, "env": env, "depends": depends,
                "array_job": str(base) if task is not None else None, "array_task": task,
                "array_count": len(tasks), "array_limit": int(limit) if limit else None,
                "submitted": time.time(),
            }
            default = "slurm-%j.out" if task is None else "slurm-%A_%a.out"
            job["stdout"] = str(folder / expand(options.get("output") or default, slurm_env(job)))
            config.write_json(QUEUE / f"{job_id}.json", job)
    start_watcher()
    return str(base)


def slurm_env(job):
    """Return the SLURM_* variables that describe a job."""
    env = {"SLURM_JOB_ID": job["id"], "SLURM_JOB_NAME": job["name"]}
    if job["array_job"]:
        env.update(
            SLURM_ARRAY_JOB_ID=job["array_job"], SLURM_ARRAY_TASK_ID=str(job["array_task"]),
            SLURM_ARRAY_TASK_COUNT=str(job["array_count"]),
        )
    if job.get("restarts"):
        env["SLURM_RESTART_COUNT"] = str(job["restarts"])
    return env


def start_watcher():
    """Make sure the background process is running while there is work."""
    log = config.STATE / "watcher.log"
    with open(log, "a") as out:
        subprocess.Popen(
            [sys.executable, "-m", "colabq.watcher"], cwd="/", stdin=subprocess.DEVNULL,
            stdout=out, stderr=out, start_new_session=True,
        )


def watched():
    """Return whether the background process is running.

    It may be about to end if no job is waiting or running, so `submit` always starts
    another, which takes over or leaves.
    """
    try:
        with open(config.STATE / "watcher.lock") as f:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def busy():
    """Return whether any job is waiting or running."""
    return any(j["state"] not in FINAL for j in jobs())


def launcher_pid(job_id):
    """Return the process handling this job, or None.

    A lock can't outlive its process, so this is right after a crash too.
    """
    try:
        with open(config.JOBS / job_id / "lock") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return int(f.read() or 0) or None
    except (FileNotFoundError, ValueError):
        pass
    return None


def state(job_id):
    """Return a job's state: DEAD if its launcher is gone, GONE if unknown."""
    job = read(job_id)
    if not job:
        return "GONE"
    late = job["state"] == "RUNNING" and time.time() - job["started"] > START_GRACE
    return "DEAD" if late and not launcher_pid(job_id) else job["state"]


def about(job_id):
    """Return a job's "id" and "stdout", the path of its output."""
    job = read(job_id) or {}
    return {"id": job.get("id", ""), "stdout": job.get("stdout")}


def cancelled(job_id):
    """Return whether the user has cancelled this job."""
    return bool((read(job_id) or {}).get("cancel"))


def grouped(found):
    """Index jobs by ID, array tasks by the array's ID too, and all by ("name", name)."""
    groups = defaultdict(list)
    for job in found:
        groups[job["id"]].append(job)
        if job["array_job"]:
            groups[job["array_job"]].append(job)
        groups["name", job["name"]].append(job)
    return groups


def blocked(job, groups, running):
    """Find out why a job cannot start yet.

    Args:
        job: The job.
        groups: Every job, as from `grouped`.
        running: Array ID to its number of running tasks.

    Returns:
        None if it can start, "never" if it never can, or a note for the user.
    """
    for kind, ids in job["depends"]:
        if kind == "singleton":
            for other in groups["name", job["name"]]:
                if order(other) < order(job) and other["state"] not in FINAL:
                    return f"waiting for job {other['id']} of the same name"
        for i in ids:
            for other in groups.get(i, ()):
                if other["state"] not in FINAL:
                    return f"waiting for job {i}"
                good = other["state"] == "COMPLETED"
                if (kind == "afterok" and not good) or (kind == "afternotok" and good):
                    return "never"
    if job["array_limit"] and running[job["array_job"]] >= job["array_limit"]:
        return "waiting for other tasks of this array"
    return None


def held_jobs():
    """Return jobs that need a machine now, oldest first.

    Jobs whose dependency can no longer be met are cancelled.
    """
    children[:] = [p for p in children if p.poll() is None]
    found = jobs()
    groups = grouped(found)
    running = Counter(j["array_job"] for j in found if j["state"] == "RUNNING")
    ready = []
    for job in found:
        if job["state"] != "PENDING":
            continue
        if job.get("cancel"):
            update(job["id"], ("PENDING",), state="CANCELLED", ended=time.time())
            continue
        why = blocked(job, groups, running)
        if why == "never":
            text = "the job it depends on did not end as required"
            if update(job["id"], ("PENDING",), state="CANCELLED", ended=time.time(), comment=text):
                notify.send(job["id"], job["name"], "CANCELLED", text, job["stdout"])
        elif why:
            if job["comment"] != why:
                comment(job["id"], why)
        else:
            ready.append({
                "id": job["id"], "gpus": list(job["gpus"]), "minutes": job["minutes"],
                "high_mem": job["high_mem"], "retries": job.get("retries", 0),
            })
    return ready


def comment(job_id, text):
    """Set the note shown next to a job."""
    if (read(job_id) or {}).get("comment") != text:
        update(job_id, comment=text)


def set_gpus(job):
    """Save a job's shorter list of GPU types."""
    update(job["id"], gpus=job["gpus"])


def cancel(job_id):
    """Cancel a job or a whole array.

    Args:
        job_id: The job's or array's ID.

    Returns:
        The IDs that were waiting or running.
    """
    hit = []
    for job in matching(job_id):
        if job["state"] in FINAL:
            continue
        hit.append(job["id"])
        if update(job["id"], ("PENDING",), state="CANCELLED", cancel=True,
                  ended=time.time(), comment=""):
            continue
        update(job["id"], cancel=True, comment="cancelling")
        pid = launcher_pid(job["id"])
        if pid:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
    return hit


def hold(job_id):
    """Do nothing: a pending job stays pending."""


def requeue(job_id, text):
    """Make a running job wait again, under the same ID.

    Args:
        job_id: The job's ID.
        text: The note to show next to it.

    Returns:
        False if the job is no longer running or has been cancelled.
    """
    with locked():
        job = read(job_id)
        if not job or job["state"] != "RUNNING" or job.get("cancel"):
            return False
        config.write_json(QUEUE / f"{job_id}.json", {
            **job, "state": "PENDING", "comment": text, "started": None,
            "restarts": job.get("restarts", 0) + 1,
        })
        return True


def describe(job_id):
    """Return what `colabq show` prints about a job or each task of an array."""
    return [
        {"id": j["id"], "name": j["name"], "state": j["state"], "note": j["comment"],
         "folder": j["workdir"], "stdout": j["stdout"], "submitted": j["submitted"]}
        for j in matching(job_id)
    ]


def split(job_id):
    """Return the ID as it is. Only Slurm renumbers array tasks."""
    return job_id


def release(job_id):
    """Start the launcher for a job.

    Args:
        job_id: The job's ID.

    Returns:
        An error message, or None.
    """
    if not update(job_id, ("PENDING",), state="RUNNING", started=time.time()):
        return "the job is no longer waiting"
    job = read(job_id)
    out = Path(job["stdout"])
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a" if job.get("restarts") else "w") as f:
            children.append(subprocess.Popen(
                [sys.executable, "-m", "colabq.launcher", "--local", job_id],
                cwd=job["workdir"], env={**os.environ, **job["env"], **slurm_env(job)},
                stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True,
            ))
    except OSError as e:
        finish(job_id, 1, f"could not start: {e}")
        return str(e)
    return None


def outcome(code, why=None, was_cancelled=False):
    """Name the state a job ends in.

    Args:
        code: Its exit code.
        why: Why it stopped, if not by itself.
        was_cancelled: Whether the user cancelled it.

    Returns:
        One of FINAL.
    """
    if was_cancelled:
        return "CANCELLED"
    if why in ("timeout", "lost"):
        return "TIMEOUT" if why == "timeout" else "PREEMPTED"
    return "FAILED" if code else "COMPLETED"


def finish(job_id, code, why=None, was_cancelled=False):
    """Record how a job ended.

    Args:
        job_id: The job's ID.
        code: Its exit code.
        why: Why it stopped, if not by itself.
        was_cancelled: Whether the user cancelled it.
    """
    result = outcome(code, why, was_cancelled)
    update(job_id, ("RUNNING",), state=result, code=code, ended=time.time(),
           comment=why if why not in (None, "timeout", "cancelled") else "")


def history():
    """Yield finished jobs, oldest first."""
    for j in jobs():
        if j["state"] in FINAL:
            yield {
                "id": j["id"], "name": j["name"], "state": j["state"],
                "code": str(j.get("code", "")), "ended": j["ended"],
                "note": j["comment"],
            }
