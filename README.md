# colabq

[![CI](https://github.com/nguyenldavid/colabq/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenldavid/colabq/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/nguyenldavid/colabq/graph/badge.svg)](https://codecov.io/gh/nguyenldavid/colabq)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/nguyenldavid/colabq/blob/main/LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://github.com/nguyenldavid/colabq/blob/main/pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
<!-- Uncomment after the first PyPI release:
[![PyPI](https://img.shields.io/pypi/v/colabq.svg)](https://pypi.org/project/colabq/)
-->

A job queue for Google Colab GPUs. You submit a script and colabq waits until
Colab has a GPU free, runs the script there, copies the results back and stops
the machine.

Google's Colab CLI gives up after a few tries when no GPU is available.
colabq keeps your jobs in a queue and tries again every few minutes.

![A job is submitted, waits for a T4, trains on MNIST with a live progress bar and brings its result back](https://raw.githubusercontent.com/nguyenldavid/colabq/main/demos/quickstart.gif)

Recorded on a real Colab T4, with the waiting shortened.

Runs on macOS and Linux. It needs no server, root access or cluster. If you
prefer real `sbatch` and `squeue`, there is also a [Slurm edition](https://github.com/nguyenldavid/colabq/blob/main/docs/slurm.md).

> colabq is an independent project. It is not affiliated with or endorsed by
> Google or SchedMD. Read [Colab's terms and colabq](https://github.com/nguyenldavid/colabq/blob/main/docs/colab-terms.md) before
> you use it.

## Before you start

- **A paid Colab balance.** Colab allows SSH, which colabq relies on, only on
  accounts with a positive [compute unit](https://colab.research.google.com/signup)
  balance. Without one, jobs wait and nothing runs.
- Python 3.12 or later, and the OpenSSH client.
- [uv](https://docs.astral.sh/uv/) for the commands below. `pipx` works too.

## Install

```bash
uv tool install git+https://github.com/nguyenldavid/colabq
colabq login     # opens Google's sign-in; Hugging Face is optional
colabq doctor    # checks that everything is in place
```

On a Linux machine without a desktop, see
[signing in on a server](https://github.com/nguyenldavid/colabq/blob/main/docs/jobs.md#signing-in-on-a-server).

## Your first job

In your project folder, save this as `job.sh`:

```bash
#!/bin/bash
#SBATCH --job-name=hello
#SBATCH --gpus=t4:1
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out

nvidia-smi
```

Then:

```bash
colabq submit job.sh    # shows the most it can cost, then asks
colabq status
colabq logs 1 -f        # follow the output
```

The whole folder is copied to Colab, so scripts can import your other files.
Files the job creates or changes are copied back.

## Commands

| Command | What it does |
|---|---|
| `colabq submit job.sh` | Queue a script. Takes common `sbatch` options |
| `colabq submit --test-only job.sh` | Check a job: its cost and which files would be copied. Queues nothing |
| `colabq status [-w]` | Waiting and running jobs, how far they are, and your balance. `-w` keeps it on screen |
| `colabq logs ID [-f]` | A job's output. `-f` follows it, with live progress bars |
| `colabq show ID` | One job in detail: why it ended, each attempt, git commit, Python, CUDA and packages |
| `colabq fetch ID` | Download the weights a job uploaded with `--save` |
| `colabq cancel ID` | Stop a job. Results so far are copied back |
| `colabq history` | Finished jobs and the units they used (estimate) |
| `colabq shell --gpu t4` | An interactive shell on a Colab machine |
| `colabq login` | Sign in to Colab and, if you like, Hugging Face |
| `colabq doctor` | Check the setup |

## Settings in a script

`#SBATCH` lines work as in Slurm. `#COLAB` lines cover the rest.

```bash
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#COLAB --gpu A100,L4          # accept either, in this order
#COLAB --data hf://datasets/ME/DATA:/content/data
#COLAB --save /content/ckpt:hf://buckets/ME/RUNS/%x-%j
#COLAB --max-file 2G          # copy back files up to 2 GB; default 100 MB
#COLAB --pip requirements.txt  # install these; conflicts are found before you pay
#COLAB --env WANDB_API_KEY    # send this variable; others stay here
#COLAB --retries 2            # run again if Colab takes the machine away
```

[docs/jobs.md](https://github.com/nguyenldavid/colabq/blob/main/docs/jobs.md) explains every setting.

## Cost and limits

- You see the worst-case cost before anything is queued. Waiting is free; a machine
  is billed from when it is granted until it is stopped.
- One GPU per job, for at most 24 hours. Colab often ends sessions at 12 hours, and
  colabq can't reserve a GPU or move you up Colab's queue.
- Your computer has to be on for a waiting job to start. A started job carries on
  without it, but **if nobody collects the results within 60 minutes of its end, the
  machine releases itself** and anything not copied back or saved is lost.
- Files over 100 MB are not copied unless you ask. See
  [getting weights back](https://github.com/nguyenldavid/colabq/blob/main/docs/jobs.md#getting-weights-and-results-back).
- For one person with their own account. No Windows, TPUs or Google Drive.

## More

[Jobs](https://github.com/nguyenldavid/colabq/blob/main/docs/jobs.md) ·
[How it works](https://github.com/nguyenldavid/colabq/blob/main/docs/design.md) ·
[Slurm edition](https://github.com/nguyenldavid/colabq/blob/main/docs/slurm.md) ·
[Similar tools](https://github.com/nguyenldavid/colabq/blob/main/docs/design.md#similar-tools) ·
[Contributing](https://github.com/nguyenldavid/colabq/blob/main/CONTRIBUTING.md) ·
[Security](https://github.com/nguyenldavid/colabq/blob/main/SECURITY.md)

[Apache-2.0](https://github.com/nguyenldavid/colabq/blob/main/LICENSE). "Colab" and "Google" are trademarks of Google LLC. "Slurm"
is a trademark of SchedMD LLC.
