"""Jobs wait in a real Slurm, held at priority 0 until a machine is granted."""

import re
import subprocess
import time


def run(*argv):
    """Run a Slurm command and return the CompletedProcess."""
    return subprocess.run(argv, capture_output=True, text=True)


def fields(line):
    """Split one line of `scontrol -o` into a dict.

    Args:
        line: The line. Values may contain spaces.

    Returns:
        Field name to value.
    """
    parts = re.split(r"(?:^|\s)([A-Z][A-Za-z:/_]*)=", line)
    return dict(zip(parts[1::2], (v.strip() for v in parts[2::2]), strict=True))


def show(job_id):
    """Read a job's fields.

    Args:
        job_id: The job's ID.

    Returns:
        A dict, empty if Slurm no longer has the job. None if Slurm did not answer.
    """
    r = run("scontrol", "show", "job", "-o", str(job_id))
    if r.returncode:
        return {} if "Invalid job id" in r.stderr + r.stdout else None
    return fields(r.stdout.splitlines()[0]) if r.stdout.strip() else {}


def state(job_id):
    """Return a job's state, GONE if unknown, or None if Slurm did not answer."""
    f = show(job_id)
    if f is None:
        return None
    return f.get("JobState", "GONE").split()[0]


def about(job_id):
    """Return a job's "id" and "stdout", the path of its output."""
    f = show(job_id) or {}
    return {"id": f.get("JobId", ""), "stdout": f.get("StdOut")}


def cancelled(job_id):
    """Return whether the job was cancelled."""
    return state(job_id) == "CANCELLED"


def held_jobs():
    """Return jobs that need a machine now, oldest first."""
    r = run("squeue", "-h", "-r", "-t", "PD", "-S", "V,i", "-o", "%i")
    if r.returncode:
        return []
    jobs = []
    for job_id in r.stdout.split():
        f = show(job_id)
        if not f:
            continue
        asked = r"colab gpus=(\S*) min=(\d+) hm=(\d)(?: retries=(\d))?"
        m = re.match(asked, f.get("AdminComment", ""))
        if not m or f.get("Priority") != "0":
            continue
        if "unfulfilled" in f.get("Dependency", "") or future(f.get("EligibleTime")):
            continue
        jobs.append({
            "id": job_id,
            "gpus": [g for g in m[1].split(",") if g],
            "minutes": int(m[2]),
            "high_mem": m[3] == "1",
            "retries": int(m[4] or 0),
        })
    return jobs


def future(stamp):
    """Return whether a Slurm time stamp is still to come."""
    try:
        return time.mktime(time.strptime(stamp, "%Y-%m-%dT%H:%M:%S")) > time.time()
    except (TypeError, ValueError):
        return False


def comment(job_id, text):
    """Set the note shown next to a job."""
    run("scontrol", "update", f"JobId={job_id}", f"Comment={text}")


def set_gpus(job):
    """Save a job's shorter list of GPU types."""
    run(
        "scontrol", "update", f"JobId={job['id']}",
        f"AdminComment=colab gpus={','.join(job['gpus'])} "
        f"min={job['minutes']} hm={int(job['high_mem'])} retries={job['retries']}",
    )


def cancel(job_id):
    """Cancel a job."""
    run("scancel", job_id)


def hold(job_id):
    """Put a job back on hold."""
    run("scontrol", "hold", job_id)


def release(job_id):
    """Let Slurm start the job.

    Args:
        job_id: The job's ID.

    Returns:
        An error message, or None.
    """
    r = run("scontrol", "release", job_id)
    return r.stderr.strip() or "scontrol failed" if r.returncode else None


def requeue(job_id, text):
    """Put a running job back on hold, under the same ID.

    Requeueing is allowed only from here on, so Slurm never repeats a job by itself.
    It stops the process that calls this.

    Args:
        job_id: The job's ID.
        text: The note to show next to it.

    Returns:
        False if the job is no longer running, or Slurm refused.
    """
    if state(job_id) != "RUNNING":
        return False
    run("scontrol", "update", f"JobId={job_id}", "Requeue=1", f"Comment={text}")
    return run("scontrol", "requeuehold", "Incomplete", job_id).returncode == 0


def describe(job_id):
    """Return what `colabq show` prints about a job, in a list. Empty if unknown."""
    f = show(job_id)
    if not f:
        return []
    return [{
        "id": f["JobId"], "name": f.get("JobName", ""), "state": state(job_id),
        "note": f.get("Comment", ""), "folder": f.get("WorkDir"), "stdout": f.get("StdOut"),
    }]


def split(job_id):
    """Return a job's final ID.

    Updating an array task separates it from the array and can renumber it.

    Args:
        job_id: The job's ID.

    Returns:
        The ID to use from now on.
    """
    if "_" in job_id:
        comment(job_id, "starting")
    return about(job_id)["id"] or job_id
