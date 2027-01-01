# How it works

```
colabq submit ──> queue ──> watcher ──────────> launcher ─────────> Colab machine
                  files     asks Colab for      one per job:        runs the script
                  or Slurm  a machine every     copies files,       in a notebook
                            3 minutes           follows output,     cell
                                                collects, stops
```

| Part | File | Job |
|---|---|---|
| Queue | `backends/local.py`, `backends/slurm.py` | Keeps the jobs. The rest is the same for both editions |
| Watcher | `watcher.py` | Asks for machines, oldest job first. Cleans up after launchers that died |
| Launcher | `launcher.py` | Takes one job from granted machine to stopped machine |
| Runner | `vm_runner.py` | Runs on Colab. Standard library only |
| Progress | `progress.py` | Finds progress in the output, and tidies bars for display |
| Copying | `sync.py` | What is sent, what comes back, and conflicts |
| Colab | `colab.py` | Every call to the Colab CLI, and what its answers mean |
| Cost | `cost.py` | Estimate and question at submit |

Without Slurm, the watcher starts with the first job and ends when nothing is
left to do.

## Asking for a machine

Each round asks once for every GPU type that is wanted.

| Colab's answer | What happens |
|---|---|
| Granted | The machine is written to disk, then the job starts |
| None free (503) | Next round |
| Limit reached (412, 429) | Wait 5 minutes, doubling up to 30 |
| Not included in your plan (400) | That type is dropped. The job is cancelled if none are left |
| Sign-in needed | The queue pauses |
| Unclear, for example a timeout | Look for a machine nobody is tracking. If there is one, pause and say so |

## Running

The launcher sends the folder and a small runner over `colab ssh`, then starts the
runner in a notebook cell with `colab exec`. The cell runs for as long as the
script does. The runner writes output and the exit code to files on the machine.
The launcher reads from where it left off, so a lost connection loses no output,
and the script is never started twice on one machine. If the script has not started
within a minute, the launcher runs the cell again.

## Load on your computer

The watcher looks at the queue every 10 seconds. That reads only files that changed.
Starting the Colab CLI is the expensive part, at about a second of CPU time and 80 MB,
so nothing may start it on every look:

- While jobs wait: once per round for the machines there are and once for every GPU type.
  Not at all if the balance covers none of the jobs.
- While the queue is paused: after a minute, then with waits that double up to 5 minutes.
- While a job runs: every 10 minutes for the balance and the machine's price. The
  launcher keeps one connection open and renews it every 3 minutes, when it copies
  files back.
- After a launcher died: at once, then with waits that double up to 5 minutes.

## Progress

There is no separate channel for progress. Bars from the script and from colabq are
written to the job's output with `\r`, and are read back from its last 8 KB. The file
is never tidied, because the launcher continues by its length on the machine.

- Upload: the position in the file that `colab ssh` is reading.
- `--data`: the disk space the target folder takes, against the size Hugging Face lists.
- colabq draws nothing while the script runs, so that it can't cut into its bars.

## Retrying

The launcher puts a job back in the queue only once Colab no longer lists the old
machine, so one job never pays for two. Each `--save` upload is followed by a list of
the files that did not change during it, and a retry compares the restored files
with that list. The balance has to cover a job before a machine is requested, on
top of what running jobs may still use.

In the Slurm edition the launcher calls `scontrol requeuehold`. Slurm is allowed to
requeue a job only from that moment, so it never repeats one by itself.

## When something fails

| Failure | What happens |
|---|---|
| Connection drops | The job continues. The launcher reconnects |
| The script never starts, for example because every connection fails | The machine is stopped. The job fails, or waits for another machine if it has retries left |
| Launcher or watcher is killed | The next watcher finds the machine in its records, follows the job to its end and stops the machine |
| Your computer sleeps or is off | The job continues to its time limit. If nobody collects the results within 60 minutes after that, the machine releases itself with the request behind Colab's `google.colab.runtime.unassign()` |
| The job is killed on the machine, for example for using too much memory | Noticed within seconds. The job fails and the machine is stopped |
| Colab ends the session | The job ends as `PREEMPTED`, or waits for another machine if it has retries left. Files already copied back or saved are kept |
| Stopping the machine fails | Tried again until Colab no longer lists it, with waits that double up to 5 minutes. If Colab can't be asked, for example because the sign-in has expired, the machine is taken to be gone 25 hours after it was granted. The job is then not retried |
| The state folder is deleted | The watcher ends |

## Security

- Your folder, the named variables and the Hugging Face token are sent over SSH.
  They are never put on a command line or in a log.
- colabq keeps no Hugging Face token. It asks the `hf` command for one when a
  machine starts, or to check a job's `hf://` addresses when you submit it, and only
  after you turned that on with `colabq login`.
- Secrets and state are readable only by you.
- Files from the machine can't be written outside your folder, through symbolic
  links, or to paths on the ignore list such as `.git`.
- The Colab CLI is limited to version 0.8.x, because colabq reads its messages.

## Known gaps

- If the computer goes off between the grant and the start of the script, the
  machine has no timer yet. Colab's own idle timeout ends it.
- Changes to Google's CLI or Colab's rules can break colabq.

## Similar tools

| Tool | What it is for |
|---|---|
| [Colab CLI](https://github.com/googlecolab/google-colab-cli) | Google's own command. `colab run` runs one script on a new machine, if one is free now. colabq is built on it |
| [slurm-colab](https://github.com/Yuma-Ichikawa/slurm-colab) | Slurm-style commands inside a Colab machine you already have |
| [colab-gpu-queue](https://github.com/danielwidhiarto/colab-gpu-queue) | Waits for a GPU and attaches to it. You run the work yourself |
| [pyslurm](https://github.com/PySlurm/pyslurm) | A Python library for programs that talk to an existing Slurm cluster. It does not provide GPUs, and colabq does not use it |
| [submitit](https://github.com/facebookincubator/submitit), [simple-slurm](https://github.com/amq92/simple_slurm) | Submit work from Python to an existing Slurm cluster |
