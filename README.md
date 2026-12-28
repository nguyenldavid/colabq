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

```console
$ colabq submit train.sh
Colab job: A100 or L4, up to 240 min
  Worst case: 32.0 compute units, at 7.52 per hour (estimate)
  Balance: 180.0 compute units
Submit? [y/N] y
Submitted job 12

$ colabq status
Balance: 180.0 compute units
ID  NAME   STATE    TIME  LIMIT    NOTE
12  train  PENDING  -     4:00:00  A100/L4 full at 14:05
```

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
| `colabq status` | Waiting and running jobs, and your balance |
| `colabq logs ID [-f]` | A job's output |
| `colabq show ID` | One job in detail: why it ended, each attempt, git commit, Python, CUDA and packages |
| `colabq cancel ID` | Stop a job. Results so far are copied back |
| `colabq history` | Finished jobs and the units they used (estimate) |
| `colabq shell --gpu t4` | An interactive shell on a Colab machine |
| `colabq login` | Sign in to Colab and, if you like, Hugging Face |
| `colabq doctor` | Check the setup |

## Settings in a script

`#SBATCH` lines work as they do in Slurm. `#COLAB` lines cover what Slurm has no
option for, and Slurm ignores them.

```bash
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#COLAB --gpu A100,L4          # accept either, in this order
#COLAB --data hf://datasets/ME/DATA:/content/data
#COLAB --save /content/ckpt:hf://buckets/ME/RUNS/%x-%j
#COLAB --env WANDB_API_KEY    # send this variable; others stay here
#COLAB --retries 2            # run again if Colab takes the machine away
```

[docs/jobs.md](https://github.com/nguyenldavid/colabq/blob/main/docs/jobs.md) explains every setting.

## Cost

- You see the worst case before anything is queued: the dearest GPU you listed,
  for the full time limit plus 15 minutes for setup and copying, times the
  number of attempts if you use `--retries`.
- Waiting costs nothing. A machine is billed from when it is granted until it is
  stopped.
- One machine runs at a time unless you change that.
- If your computer is asleep or off when a job ends, the machine releases itself
  after 60 minutes. Results that were not copied back or saved by then are lost.
- Prices start as [third-party measurements](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)
  and are replaced by the rates your account is charged.

## Limits

- One GPU on one machine per job, for at most 24 hours. Colab often ends
  sessions at 12 hours.
- colabq can't reserve a GPU or move you ahead of other Colab users.
- Files over 100 MB are not copied either way. Use `--data` and `--save`.
- Your computer has to be on for a waiting job to start. A job that has started
  carries on without it.
- For one person with their own account. It must not be offered to others as a
  service.
- No Windows, TPUs or Google Drive.

## Similar tools

| Tool | What it is for |
|---|---|
| [Colab CLI](https://github.com/googlecolab/google-colab-cli) | Google's own command. `colab run` runs one script on a new machine, if one is free now. colabq is built on it |
| [slurm-colab](https://github.com/Yuma-Ichikawa/slurm-colab) | Slurm-style commands inside a Colab machine you already have |
| [colab-gpu-queue](https://github.com/danielwidhiarto/colab-gpu-queue) | Waits for a GPU and attaches to it. You run the work yourself |
| [pyslurm](https://github.com/PySlurm/pyslurm) | A Python library for programs that talk to an existing Slurm cluster. It does not provide GPUs, and colabq does not use it |
| [submitit](https://github.com/facebookincubator/submitit), [simple-slurm](https://github.com/amq92/simple_slurm) | Submit work from Python to an existing Slurm cluster |

## More

- [Jobs](https://github.com/nguyenldavid/colabq/blob/main/docs/jobs.md): every setting, data, results and troubleshooting
- [Colab's terms and colabq](https://github.com/nguyenldavid/colabq/blob/main/docs/colab-terms.md)
- [Slurm edition](https://github.com/nguyenldavid/colabq/blob/main/docs/slurm.md)
- [How it works](https://github.com/nguyenldavid/colabq/blob/main/docs/design.md)
- [Contributing](https://github.com/nguyenldavid/colabq/blob/main/CONTRIBUTING.md) and [security](https://github.com/nguyenldavid/colabq/blob/main/SECURITY.md)

## License

[Apache-2.0](https://github.com/nguyenldavid/colabq/blob/main/LICENSE). "Colab" and "Google" are trademarks of Google LLC. "Slurm"
is a trademark of SchedMD LLC.
