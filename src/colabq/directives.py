"""Read #COLAB lines, and the few #SBATCH values that decide cost."""

import re
import shlex

GPUS = ("T4", "L4", "G4", "A100", "H100")
MAX_RETRIES = 5
MAX_FILE = 100 * 2**20
MOST_MAX_FILE = 5 * 2**30
VALUED = ("--gpu", "--data", "--save", "--env", "--pip", "--retries", "--max-file")


class BadRequest(Exception):
    """A job asks for something colabq cannot do. The message is for the user."""


def parse_script(text):
    """Read a script's #COLAB options.

    Only lines before the first command count, as with sbatch.

    Args:
        text: The script.

    Returns:
        A dict with "gpus", "high_mem", "data", "save", "env", "pip",
        "interactive", "retries" and "max_file", in bytes.

    Raises:
        BadRequest: An option is unknown or its value is wrong.
    """
    opts = {
        "gpus": [], "high_mem": False, "data": [], "save": [], "env": [], "pip": [],
        "interactive": False, "retries": 0, "max_file": MAX_FILE,
    }
    for words in header(text, "#COLAB"):
        while words:
            name, eq, value = words.pop(0).partition("=")
            if name in ("--high-mem", "--interactive"):
                opts[name.removeprefix("--").replace("-", "_")] = True
                continue
            if name not in VALUED:
                raise BadRequest(f"unknown #COLAB option: {name}")
            if not eq:
                if not words:
                    raise BadRequest(f"#COLAB {name} needs a value")
                value = words.pop(0)
            match name:
                case "--gpu":
                    opts["gpus"] = gpu_list(value)
                case "--env":
                    opts["env"] += variables(value)
                case "--pip":
                    opts["pip"].append(requirements(value))
                case "--data":
                    opts["data"].append(data_source(value))
                case "--save":
                    opts["save"].append(save_target(value))
                case "--retries":
                    opts["retries"] = retries(value)
                case "--max-file":
                    opts["max_file"] = max_file(value)
    if opts["interactive"] and opts["retries"]:
        raise BadRequest("#COLAB --retries does not work with --interactive")
    return opts


def header(text, mark):
    """Yield the words of each marked line before a script's first command.

    Args:
        text: The script.
        mark: "#COLAB" or "#SBATCH".

    Yields:
        A list of words, without the mark and any comment.
    """
    for line in map(str.strip, text.splitlines()):
        if line and not line.startswith("#"):
            return
        start, *rest = line.split(maxsplit=1) or [""]
        if start == mark and rest:
            yield shlex.split(rest[0], comments=True)


def variables(value):
    """Return the names in an --env value, or raise BadRequest."""
    names = value.split(",")
    for name in names:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise BadRequest(f"#COLAB --env takes variable names, not {name!r}")
    return names


def requirements(value):
    """Return the path in a --pip value, or raise BadRequest."""
    if not value or value.startswith(("/", "~", "-")) or ".." in value.split("/"):
        raise BadRequest("#COLAB --pip takes a file in your folder, such as requirements.txt")
    return value.removeprefix("./")


def retries(value):
    """Return the number in a --retries value, or raise BadRequest."""
    if not re.fullmatch(r"\d+", value) or int(value) > MAX_RETRIES:
        raise BadRequest(f"#COLAB --retries takes a number from 0 to {MAX_RETRIES}")
    return int(value)


def max_file(value):
    """Return the bytes in a --max-file value such as 500M or 2G, or raise BadRequest."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([MG])B?", value.upper())
    size = m and int(float(m[1]) * 2 ** {"M": 20, "G": 30}[m[2]])
    if not size or size > MOST_MAX_FILE:
        raise BadRequest("#COLAB --max-file takes a size such as 500M or 2G, at most 5G")
    return size


def data_source(value):
    """Return [address, folder] from a --data value, or raise BadRequest."""
    url, sep, dest = value.rpartition(":")
    if not sep or not url.startswith("hf://") or not dest.startswith("/"):
        raise BadRequest("#COLAB --data must look like hf://datasets/me/data:/content/data")
    return [url, dest]


def save_target(value):
    """Return [folder, bucket] from a --save value, or raise BadRequest."""
    src, _, dest = value.partition(":")
    if not src.startswith("/") or not dest.startswith("hf://buckets/"):
        raise BadRequest("#COLAB --save must look like /content/out:hf://buckets/me/runs/%j")
    return [src, dest]


def gpu_list(value):
    """Read a list of GPU types.

    Args:
        value: Comma-separated types, for example "a100,l4".

    Returns:
        The types in upper case, in the same order.

    Raises:
        BadRequest: A type is unknown or listed twice.
    """
    gpus = [g.strip().upper() for g in value.split(",")]
    for i, g in enumerate(gpus):
        if g not in (*GPUS, "CPU"):
            raise BadRequest(f"unknown GPU {g!r}; use {', '.join(GPUS)}")
        if g in gpus[:i]:
            raise BadRequest(f"{g} is listed twice")
    return gpus


def sbatch_gpu(options):
    """Read the GPU type from options such as --gpus and --gres.

    Args:
        options: sbatch's options.

    Returns:
        The type in upper case, or None if none is named.

    Raises:
        BadRequest: More than one GPU is asked for.
    """
    for key in ("gpus", "gpus-per-node", "gpus-per-task", "gres"):
        value = options.get(key)
        if not value or value == "none":
            continue
        value = re.sub(r"^(gres[/:])?gpu:?", "", value)
        kind, _, count = value.rpartition(":")
        if not kind and not count.isdigit():
            kind, count = count, "1"
        if count not in ("", "1"):
            raise BadRequest("Colab machines have one GPU; ask for one")
        return kind.upper() or None
    return None


def minutes(value):
    """Read a Slurm time limit.

    Args:
        value: A --time value such as "90", "4:00:00" or "1-12". None means one hour.

    Returns:
        Whole minutes, rounded up.

    Raises:
        BadRequest: The value cannot be read or is zero.
    """
    if not value:
        return 60
    days, dash, rest = value.partition("-")
    if not dash:
        days, rest = "0", value
    try:
        parts = [int(x) for x in rest.split(":")]
        if dash:
            h, m, s = (parts + [0, 0])[:3]
        elif len(parts) == 1:
            h, m, s = 0, parts[0], 0
        elif len(parts) == 2:
            h, (m, s) = 0, parts
        else:
            h, m, s = parts
        total = int(days) * 86400 + h * 3600 + m * 60 + s
    except ValueError:
        raise BadRequest(f"cannot read --time={value}") from None
    if total <= 0:
        raise BadRequest("--time must be more than zero")
    return -(-total // 60)


def array_tasks(value):
    """Read the task numbers of an array.

    Args:
        value: An --array value such as "0-9%2" or "1,4,9".

    Returns:
        The numbers, sorted.

    Raises:
        BadRequest: The value cannot be read.
    """
    tasks = set()
    for part in value.split("%")[0].split(","):
        span, _, step = part.partition(":")
        first, dash, last = span.partition("-")
        try:
            if dash:
                tasks.update(range(int(first), int(last) + 1, int(step or 1)))
            else:
                tasks.add(int(first))
        except ValueError:
            raise BadRequest(f"cannot read --array={value}") from None
    if not tasks or min(tasks) < 0:
        raise BadRequest(f"cannot read --array={value}")
    return sorted(tasks)


def array_size(value):
    """Return the number of tasks in an --array value, or 1 without one."""
    return len(array_tasks(value)) if value else 1


def expand(text, env):
    """Fill in Slurm's %j, %x, %A and %a.

    Args:
        text: A file name or --save destination.
        env: The job's SLURM_* variables.

    Returns:
        The text with the values in place.
    """
    job = env.get("SLURM_JOB_ID", "0")
    values = {
        "j": job,
        "x": env.get("SLURM_JOB_NAME", "job"),
        "A": env.get("SLURM_ARRAY_JOB_ID", job),
        "a": env.get("SLURM_ARRAY_TASK_ID", "0"),
        "%": "%",
    }
    return re.sub(r"%([jxAa%])", lambda m: values[m[1]], text)
