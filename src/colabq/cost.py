"""Price a job and ask before it is submitted.

As a program it is called by the Slurm cli_filter plugin and prints an approval
token if you say yes; the submit plugin rejects jobs whose token does not match.
"""

import contextlib
import json
import os
import sys
import time
from pathlib import Path

from . import colab, config, preflight
from .directives import GPUS, BadRequest, array_size, minutes, parse_script, sbatch_gpu

RATES = {"CPU": 0.08, "T4": 1.2, "L4": 1.71, "A100": 7.52, "G4": 8.71}
ERROR_NOTE = "Note: --error stays empty; error messages go to the --output file."
known = {}


def rate_key(gpu, high_mem):
    """Return the name under which a machine's price is stored."""
    return gpu + ("-highmem" if high_mem else "")


def rate(gpu, high_mem=False):
    """Look up the price of a machine.

    Args:
        gpu: A GPU type, or "CPU".
        high_mem: Whether it is the larger-memory machine.

    Returns:
        Compute units per hour, or None if unknown. A rate seen on this account
        wins over the built-in one.
    """
    seen = config.read_json(config.RATES, {})
    key = rate_key(gpu, high_mem)
    if key in seen:
        return seen[key]
    return RATES.get(gpu) if not high_mem or gpu == "A100" else None


def estimate(gpus, mins, high_mem=False, tasks=1, retries=0):
    """Price the worst case: the dearest GPU for the full time.

    Args:
        gpus: The GPU types the job accepts.
        mins: The time limit in minutes.
        high_mem: Whether the job wants the larger-memory machine.
        tasks: The number of array tasks.
        retries: How often each may run again after losing its machine.

    Returns:
        A tuple of the compute units and a list of GPUs with unknown rates.
    """
    rates = {g: rate(g, high_mem) for g in gpus}
    known = [r for r in rates.values() if r is not None]
    units = max(known, default=0) * (mins + config.OVERHEAD_MIN) / 60 * tasks * (1 + retries)
    return units, [g for g, r in rates.items() if r is None]


def attempts(record):
    """List every machine a job has had, with its estimated cost.

    Args:
        record: The contents of its job.json.

    Returns:
        A list of the records, oldest first, each with "minutes_billed" and "units"
        added. "units" is None if the rate is unknown.
    """
    found = []
    for a in [*record.get("attempts", []), record]:
        if "granted" not in a:
            continue
        hours = max(0, a.get("stopped", time.time()) - a["granted"]) / 3600
        price = rate(a["gpu"], a["high_mem"])
        found.append({
            **a, "minutes_billed": hours * 60, "units": None if price is None else hours * price,
        })
    return found


def machines():
    """List the records of jobs whose machine is not confirmed gone.

    A record is read again only if it was replaced, so a long history costs little.
    """
    found = {}
    with contextlib.suppress(FileNotFoundError), os.scandir(config.JOBS) as entries:
        for entry in entries:
            path = f"{entry.path}/job.json"
            try:
                st = os.stat(path)  # noqa: PTH116
            except OSError:
                continue
            mark = (st.st_ino, st.st_mtime_ns)
            seen = known.get(path)
            if not seen or seen[0] != mark:
                record = config.read_json(path)
                seen = (mark, record if record and record.get("stage") != "done" else None)
            found[path] = seen
    known.clear()
    known.update(found)
    return [record for _, (_, record) in sorted(found.items()) if record]


def reserved(records):
    """Add up what running jobs may still use before their time limits.

    Args:
        records: Their records, as from `machines`.

    Returns:
        Compute units. A machine with an unknown rate counts as nothing.
    """
    total = 0
    for s in records:
        left = s["minutes"] + config.OVERHEAD_MIN - (time.time() - s["granted"]) / 60
        total += max(0, left) / 60 * (rate(s["gpu"], s["high_mem"]) or 0)
    return total


def token(gpus, mins, high_mem, tasks, retries):
    """Return the text that proves this exact request was accepted."""
    return f"colab-ok:{','.join(gpus)}:{mins}:{int(high_mem)}:{retries}:{tasks}"


def balance():
    """Return the balance in compute units, or None if it cannot be read.

    A figure the watcher saved in the last 15 minutes is used as is.
    """
    seen = config.read_json(config.WATCHER, {})
    if time.time() - seen.get("balance_at", 0) < 900:
        return seen["balance"]
    found = colab.usage()
    return found and found["balance"]


def check_gpus(gpus):
    """Check the list of GPU types.

    Args:
        gpus: The types the job accepts.

    Raises:
        BadRequest: The list is empty or has an unknown type.
    """
    if not gpus:
        raise BadRequest("name a GPU, for example --gpus=t4:1 or #COLAB --gpu A100,L4")
    if unknown := next((g for g in gpus if g not in (*GPUS, "CPU")), None):
        raise BadRequest(f"unknown GPU {unknown!r}; use {', '.join(GPUS)}")


def script(options):
    """Return the text of the script to submit, or "" with --wrap or without one.

    Args:
        options: sbatch's options, plus "argv" with the script and its arguments.

    Raises:
        OSError: The script cannot be read.
    """
    argv = options.get("argv") or []
    if not argv or options.get("wrap"):
        return ""
    path = Path(argv[0])
    if options.get("chdir") and not path.is_file():
        path = Path(options["chdir"]) / argv[0]
    return path.read_text(errors="replace")


def request(options):
    """Read what a submission asks for.

    Args:
        options: sbatch's options, plus "argv" with the script and its arguments.

    Returns:
        A tuple of the GPU types, minutes, high memory or not, array tasks and retries.

    Raises:
        BadRequest: The request makes no sense on Colab.
        OSError: The script cannot be read.
    """
    opts = parse_script(script(options))
    named = sbatch_gpu(options)
    gpus = opts["gpus"] or ([named] if named else [])
    check_gpus(gpus)
    return (
        gpus,
        minutes(options.get("time")),
        opts["high_mem"],
        array_size(options.get("array")),
        opts["retries"],
    )


def make_output_folders(options):
    """Create the output folders.

    Slurm fails a job, with no message, if its output folder is missing.

    Args:
        options: sbatch's options.
    """
    for key in ("output", "error"):
        folder = Path(options.get(key) or "").parent
        if folder != Path() and "%" not in str(folder):
            (Path(options.get("chdir") or "") / folder).mkdir(parents=True, exist_ok=True)


def summary(gpus, mins, high_mem=False, tasks=1, retries=0):
    """Describe a request and the most it can cost.

    Args:
        gpus: The GPU types the job accepts.
        mins: The time limit in minutes.
        high_mem: Whether the job wants the larger-memory machine.
        tasks: The number of array tasks.
        retries: How often each may run again after losing its machine.

    Returns:
        The text.
    """
    units, unknown = estimate(gpus, mins, high_mem, tasks, retries)
    have = balance()
    lines = [
        f"Colab job: {' or '.join(gpus)}{' (high memory)' if high_mem else ''}, "
        f"up to {mins} min" + (f", {tasks} tasks" if tasks > 1 else "")
        + (f", up to {retries + 1} attempts" if retries else "")
    ]
    if units:
        shown = f"{units:.1f}" if units >= 0.1 else "under 0.1"
        hourly = max(filter(None, (rate(g, high_mem) for g in gpus)))
        lines.append(f"  Worst case: {shown} compute units, at {hourly:g} per hour (estimate)")
    if unknown:
        lines.append(f"  Rate unknown for: {', '.join(unknown)}. It may cost more.")
    if have is not None:
        lines.append(f"  Balance: {have:.1f} compute units")
        if units > have:
            lines.append("  This is more than your balance.")
    return "\n".join(lines)


def approve(request, yes=False, note=""):
    """Show the worst case and ask on the terminal.

    Args:
        request: The arguments for `summary`.
        yes: Accept without asking. COLAB_APPROVE=1 does the same.
        note: A line to show below the cost.

    Returns:
        True if accepted.
    """
    text = "\n".join(filter(None, (summary(*request), note)))
    if yes or os.environ.get("COLAB_APPROVE") == "1":
        print(text, file=sys.stderr)
        return True
    try:
        with open("/dev/tty", "r+b", buffering=0) as tty:
            tty.write((text + "\nSubmit? [y/N] ").encode())
            if tty.readline().strip().lower() in (b"y", b"yes"):
                return True
            print("Not submitted.", file=sys.stderr)
    except OSError:
        print(text, file=sys.stderr)
        print("colabq: set COLAB_APPROVE=1 to approve without a terminal", file=sys.stderr)
    return False


def main():
    """Price the request in the first argument, ask, and print the token.

    Returns:
        The exit code.
    """
    if config.STATE.exists() and config.STATE.stat().st_uid != os.getuid():
        print("colabq: only the owner of this Colab account can submit; "
              "Colab's terms do not allow sharing access to it", file=sys.stderr)
        return 1
    try:
        options = json.loads(sys.argv[1])
        asked = request(options)
        text = script(options)
        folder = Path(options.get("chdir") or "").resolve()
        note = "\n".join(f"  {x}" for x in preflight.check(text, parse_script(text), folder))
    except (BadRequest, OSError, ValueError) as e:
        print(f"colabq: {e}", file=sys.stderr)
        return 1
    if not approve(asked, "test-only" in options, note):
        return 1
    if options.get("error"):
        print(ERROR_NOTE, file=sys.stderr)
    make_output_folders(options)
    print(token(*asked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
