# Jobs

- [Submitting](#submitting)
- [`#SBATCH` options](#sbatch-options)
- [`#COLAB` options](#colab-options)
- [Your folder](#your-folder)
- [Getting weights and results back](#getting-weights-and-results-back)
- [Large files](#large-files)
- [Losing the machine](#losing-the-machine)
- [Progress](#progress)
- [Notifications](#notifications)
- [Looking at a job](#looking-at-a-job)
- [Environment variables](#environment-variables)
- [On the Colab machine](#on-the-colab-machine)
- [Interactive shell](#interactive-shell)
- [Signing in on a server](#signing-in-on-a-server)
- [Settings](#settings)
- [Troubleshooting](#troubleshooting)

## Submitting

```bash
colabq submit [options] SCRIPT [arguments]
colabq submit --gpu t4 --wrap "python train.py"
```

Options on the command line win over the same option in the script. colabq
shows the worst-case cost and asks. In a script or cron, accept it with `--yes`
or `COLAB_APPROVE=1`.

`colabq submit --gpu a100,l4` sets the GPUs from the command line.

`colabq submit --test-only job.sh` checks the options and shows the cost, how many
files would be copied and which would stay behind. It queues nothing.

Before a job is queued, colabq looks for mistakes that would waste a machine: syntax
errors in a shell script, and `--data` and `--save` addresses that don't exist or that
your sign-in can't open, and [`--pip` files](#packages) whose versions conflict. For the addresses it asks Hugging Face, with the same sign-in
the job would use. If there is no answer, the job is queued with a warning. macOS has
an old bash, so there a syntax error is only a warning too.

Submit from a project folder. Your home folder is refused, because the whole
folder is copied to Colab.

## `#SBATCH` options

Put them before the first command in the script. They also work on the command
line.

| Option | Meaning |
|---|---|
| `--gpus=t4:1` | One GPU, by type: `t4`, `l4`, `g4`, `a100` or `h100`. Needed unless you use `#COLAB --gpu`. Which types you can get depends on your account. `--gres=gpu:t4:1` works too |
| `--time=04:00:00` | How long the script may run. Default 1 hour, at most 24 |
| `--job-name=NAME` | Shown in `status` and used for `%x` |
| `--output=FILE` | Default `slurm-%j.out`. `%j` is the job ID, `%x` the name, `%A` the array's ID, `%a` the task number. Missing folders are created |
| `--array=0-9%2` | One job per number. `%2` means at most 2 at once |
| `--dependency=afterok:ID` | Start after another job. `afterany` and `afternotok` work too. `singleton` waits for earlier jobs with the same name, so submitting twice never runs both at once |
| `--chdir=FOLDER` | The project folder to copy. Default: where you are |

- `--error` is accepted but stays empty. Error messages go to the output file.
- `--account`, `--partition`, `--qos`, `--mem`, `--cpus-per-task`,
  `--constraint` and mail options are ignored, and colabq says so. Colab
  decides the size of the machine.
- More than one GPU, node or task is refused, and so is any other option.

## `#COLAB` options

| Option | Meaning |
|---|---|
| `--gpu A100,L4` | GPUs you accept, tried in this order. Replaces `--gpus`. `CPU` gets a machine without a GPU |
| `--high-mem` | The machine with more memory, where Colab offers one |
| `--data hf://datasets/ME/DATA:/content/data` | Download before the script starts |
| `--save /content/ckpt:hf://buckets/ME/RUNS/%x-%j` | Upload a folder every 10 minutes and at the end |
| `--max-file 2G` | Copy files up to this size back to your folder. Default 100 MB, at most 5 GB. See [below](#getting-weights-and-results-back) |
| `--pip requirements.txt` | Install these packages before the script starts. See [below](#packages) |
| `--env NAME,OTHER` | Send these environment variables |
| `--retries 2` | Run again, up to this often, if [Colab takes the machine away](#losing-the-machine). Default 0, at most 5 |

`--data`, `--save` and `--pip` can be used more than once.

## Your folder

The folder is copied when the job starts, not when you submit. If you edit a
file while the job waits, the job gets the edited version. The script itself is
fixed when you submit.

New and changed files come back about every 3 minutes and at the end. If you
changed the same file in the meantime, yours is kept and the job's version is
saved next to it as `NAME.jobID`.

**Not copied**

- `.git`, virtual environments, caches, `node_modules`
- Files that probably hold secrets: `.env`, `*.pem`, `*.key`, SSH keys,
  `credentials.json`. The job's output lists any that were left out.
- Files over 100 MB, in either direction. The folder can be 1 GB in total.
  `--max-file` raises the limit for files coming back.
- `colabq-saved`, where `colabq fetch` puts its downloads.
- Anything listed in a `.colabignore` file, one pattern per line. A line such as
  `!.env` allows a file that is refused by default.
  `/data` means only the one at the top of the folder.

The same rules apply to files coming back.

## Packages

Colab's machines come with about 700 packages, PyTorch among them. Add your own with a
requirements file in your folder:

```bash
#COLAB --pip requirements.txt
```

- They are installed next to Colab's, with `uv` or else `pip`, before downloads and
  your script. The machine is billed meanwhile, and it counts towards `--time`.
  If it fails, the job ends there.
- **Versions that can't go together are refused at submit**, before anything is billed:

  ```console
  $ colabq submit job.sh
  colabq: #COLAB --pip requirements.txt: No solution found when resolving dependencies
  Because transformers>=5.27.0 depends on huggingface-hub>=2.4.0 and huggingface-hub>=2.4.0
  depends on click>=8.4.2 [...] And because you require click==8.4.1 and transformers>=5.27.0,
  we can conclude that your requirements are unsatisfiable.
  ```

- The check needs `uv` on your computer. It asks the package index and installs nothing.
  Where it can't tell, you get a warning and the job is queued: packages that have to be
  built from source, Colab's own builds such as `torch==2.14.1+cu130`, or no connection.
- It doesn't compare your file with the packages already on the machine. A pin such as
  `numpy<2` can break one of those. `colabq show ID` lists what changed.
- Packages that your script installs itself, for example with `pip install`, are not
  checked.

## Getting weights and results back

| What | How | When it arrives |
|---|---|---|
| Files up to 100 MB in your folder | Nothing to do | About every 3 minutes, and at the end |
| Larger files, without a Hugging Face account | `#COLAB --max-file 2G` | Once, when the script has ended |
| Weights and checkpoints of long jobs | `#COLAB --save` and `colabq fetch` | In the bucket every 10 minutes and at the end; here when you ask |

```bash
#COLAB --save /content/ckpt:hf://buckets/ME/RUNS/%x-%j    # in the script
```

```bash
colabq fetch 12             # to colabq-saved/12/ckpt
colabq fetch 12 weights     # to weights/ckpt
```

- **Anything else is gone when the machine stops.** Files outside your folder come
  back only with `--save`. The job's output names files that were too large.
- `--max-file` copies through your own connection, and the machine is billed
  meanwhile. If Colab takes the machine away first, those files are lost. For long
  jobs or many gigabytes, use `--save`.
- `colabq fetch` also works while the job runs, and for a whole array. It compares
  the sizes with the last complete upload and names files that differ. It downloads
  nothing if the disk is too full.

## Large files

Large files go directly between Hugging Face and Colab, not through your
computer.

**`--data`** accepts `hf://datasets/NAME/REPO`, `hf://models/NAME/REPO` and
`hf://buckets/NAME/BUCKET`. Add `@REVISION` or `/SUBFOLDER` to a dataset or model
for a part of it. The download counts towards `--time` and the machine is billed
during it.

**`--save`** uploads to a [Storage Bucket](https://huggingface.co/docs/hub/storage-buckets).
Create the bucket first. If it can't be written to, the job stops before your
script runs. Nothing is ever deleted from the bucket. colabq adds one small file,
`.colabq-files.json`, with the sizes of the files it saved.

Private data and `--save` need you to be signed in to Hugging Face. colabq uses
the `hf` command for this:

```bash
uv tool install huggingface_hub
colabq login --hf-only    # opens hf's browser sign-in
```

If `hf` is already signed in, colabq uses that account. When a machine starts,
colabq asks `hf` for its current token and sends it along. `hf` renews a browser
sign-in when less than a day is left, so the token lasts for the whole job.

Your script can read the token as `HF_TOKEN`, and a browser sign-in is not limited
to one repository. To give jobs less access, run `hf auth login` with a
[fine-grained token](https://huggingface.co/settings/tokens) before
`colabq login --hf-only`. To stop sending a token, remove `"hf"` from
`~/.config/colabq/settings.json`.

Scripts can also use other storage, for example with `wget` or `gcloud storage`.

## Losing the machine

Colab can end a session at any time. By default the job then ends as `PREEMPTED`.
With `--retries` it goes back in the queue under the same ID:

```bash
#COLAB --gpu A100,L4
#COLAB --retries 2
#COLAB --save /content/ckpt:hf://buckets/ME/RUNS/%x-%j

if [ -e /content/ckpt/last.pt ]; then
  python train.py --resume /content/ckpt/last.pt
else
  python train.py
fi
```

- The script starts again from the top. Your folder is sent as it was last copied
  back, and every `--save` folder is downloaded before the script starts. Loading
  the checkpoint is up to your script.
- `SLURM_RESTART_COUNT` is 1 on the first retry, 2 on the second. It isn't set on
  the first run.
- Each attempt gets the full `--time` and can cost the full amount, so the
  question at submit counts all of them.
- Use `%j` in the `--save` address, so that two jobs don't share checkpoints.
- Write a checkpoint under a temporary name and rename it when it is complete.
  Otherwise an upload can catch it half written. Files that don't match the last
  complete upload are named in the output, by size only.

`--retries` also covers a machine on which your script never started, for example
because the connection failed during setup.

A job is not retried after an error in the script, at its time limit, or if you
cancel it. It is also not retried if colabq can't confirm that the old machine is
gone, or if your computer was out of touch for longer than `release_minutes`,
because the job may have ended in the meantime.

## Progress

```console
$ colabq status
ID  NAME   STATE    TIME     LIMIT    PROGRESS            NOTE
12  train  RUNNING  0:41:10  4:00:00  42%, 55:12 left     on Colab A100
13  eval   PENDING  -        1:00:00  -                   waiting for a Colab machine
```

- `colabq status -w` keeps this on screen. `colabq logs ID -f` shows progress bars
  live and, while the job waits, for how long and when Colab is asked again.
- PROGRESS is read from the end of the job's output. It understands `tqdm` (and so
  the Hugging Face Trainer), Keras, and lines such as `epoch 3/10`. The time left is
  the bar's own estimate, so with nested bars it is that of the one drawn last.
- Below 1% no time left is shown, because the first steps are often slow.
- `may pass its time limit` means that the bar expects to need longer than `--time`
  leaves.
- colabq draws bars too: for your folder on its way to Colab, `--data`, copying back
  at the end and the last `--save`. The total isn't always known, and an upload to
  `--save` shows only its size and the time.
- The output file keeps every redraw. `colabq logs` prints only the last one of each
  bar. `tqdm` redraws once a second; to change that, set `TQDM_MININTERVAL` and send
  it with `#COLAB --env`.
- In the Slurm edition, `colabq show` and `colabq logs` have this, `status` does not.

## Notifications

Put a command in `~/.config/colabq/settings.json`. It runs in `sh` when a job starts,
goes back in the queue for a retry, or ends:

```json
{ "notify_cmd": "osascript -e \"display notification \\\"$COLABQ_JOB_STATE\\\" with title \\\"$COLABQ_JOB_NAME\\\"\"" }
```

It gets `COLABQ_JOB_ID`, `COLABQ_JOB_NAME`, `COLABQ_JOB_STATE` (`RUNNING`, `PENDING`
for a retry, `COMPLETED`, `FAILED`, `TIMEOUT`, `CANCELLED` or `PREEMPTED`),
`COLABQ_JOB_NOTE` and `COLABQ_JOB_OUTPUT`, the path of the output. What it prints goes
to `~/.local/state/colabq/notify.log`. Interactive shells, and jobs you cancel while
they wait, send nothing.

## Looking at a job

```console
$ colabq show 12
Job:       12 (train)
State:     COMPLETED
Folder:    /home/me/project
Output:    /home/me/project/logs/train-12.out
Commit:    0f3c1d9e... with uncommitted changes
Software:  Python 3.13.18, CUDA 13.0, driver 580.1.2, 712 packages
Changed:   numpy 2.4.6 -> 1.26.4; 9 added
Full list: /home/me/.local/state/colabq/jobs/12/environment.json

ATTEMPT  GPU   GRANTED              RAN      BILLED  UNITS~  ENDED BY
1        A100  2026-12-01 14:05:10  2:10:44  133m    16.67   Colab took the machine away
2        L4    2026-12-01 16:31:02  1:52:09  114m    3.25
```

- The commit is the one your folder was at when the job started. New files that
  git doesn't track yet are not mentioned.
- The software is what Colab's own Python had when the script ended, and "Changed" is
  what the script did to it. The list from before the script is next to the full one,
  in `base-environment.json`. Packages in an environment that your script made are
  not listed.
- The newest list of what Colab itself installs is in
  `~/.local/state/colabq/base-env/`, one file per GPU type.

## Environment variables

Only these reach the Colab machine:

- `SLURM_JOB_ID`, `SLURM_JOB_NAME`, `SLURM_SUBMIT_DIR` and, for arrays,
  `SLURM_ARRAY_JOB_ID`, `SLURM_ARRAY_TASK_ID` and `SLURM_ARRAY_TASK_COUNT`
- `SLURM_RESTART_COUNT`, on a retry
- `HF_TOKEN`, if you signed in to Hugging Face with `colabq login`
- Variables you name with `#COLAB --env`

For an array task, `SLURM_JOB_ID` looks like `12_3`.

## On the Colab machine

- Your folder is at `/content/job/FOLDER`, and the script starts there.
- Python, PyTorch and the other packages Colab installs are available. Add yours
  with `pip install` in the script.
- Everything is gone when the job ends, except files copied back or saved.
- `srun COMMAND` runs the command once. `module load` doesn't exist.
- At the time limit the script gets a `SIGTERM`, then 30 seconds to finish.
  `colabq cancel` does the same.

## Interactive shell

```bash
cd myproject
colabq shell --gpu a100,l4 --time 1:00:00
```

It waits for a machine like any job. Leaving the shell or closing the terminal
stops the machine. Colab may also stop it if it looks idle; colabq does nothing
to prevent that. For long work, submit a job.

## Signing in on a server

The Colab CLI keeps your sign-in in the system's keyring. A Linux machine
without a desktop usually has none that works. Use one of these instead:

```bash
# Keep the sign-in in a file that only you can read. It is not encrypted.
uv tool install --force 'colabq[server] @ git+https://github.com/nguyenldavid/colabq'
colabq login --file-keyring
```

```bash
# Or use Google Cloud's sign-in, if you have the gcloud command.
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
colabq login --adc
```

## Settings

Optional, in `~/.config/colabq/settings.json`:

```json
{ "max_machines": 1, "release_minutes": 60, "interval": 180 }
```

| Setting | Meaning |
|---|---|
| `max_machines` | How many Colab machines may run at once. Colab has its own limit too |
| `release_minutes` | How long a machine waits for your computer to collect results before it releases itself |
| `notify_cmd` | A command for [notifications](#notifications) |
| `interval` | Seconds between rounds of asking for a machine. At least 120. Read when the watcher starts |

Jobs, logs and state are in `~/.local/state/colabq`. colabq uses its own list of
Colab sessions and its own SSH key, and never touches machines you start
yourself.

## Troubleshooting

Start with `colabq doctor`.

| What you see | What it means |
|---|---|
| `A100/L4 full at 14:05` | Colab had none free. It will be tried again. Listing more types helps |
| `Colab refused (limit); waiting 5 min` | You have too many machines, or reached a usage limit. The wait grows to 30 minutes |
| `Your Colab balance is 0` | Add compute units. Jobs stay in the queue |
| `needs 32.0 compute units, balance 10.0` | The worst case is more than you have. Shorten `--time` or add units |
| `... 9.4 kept for running jobs` | The balance covers this job, but not together with what running jobs may still use |
| `Could not read your Colab balance` | A network problem, or your sign-in has expired: `colabq login` |
| `Colab may have started an untracked machine` | An answer from Colab was unclear. Check *Manage sessions* in Colab. The queue continues once that machine is gone |
| `cancelled: this account cannot use H100` | Your plan doesn't include that GPU |
| `Colab took the machine away` | Colab ended the session. Files copied back or saved before that are kept. See [`--retries`](#losing-the-machine) |
| Jobs stay `PENDING` after a restart | Run `colabq status`. It starts the queue again |

The watcher's log is `~/.local/state/colabq/watcher.log`. Each job has its own in
`~/.local/state/colabq/jobs/ID/launcher.log`.
