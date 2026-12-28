# Slurm edition

The same queue behind a real Slurm, so `sbatch`, `squeue`, `scancel`, arrays and
dependencies are Slurm's own. Choose it if you have scripts and habits from a
cluster. Otherwise the ordinary colabq command is simpler.

Colab machines don't join the cluster. Slurm runs on one computer and manages
the waiting.

## Install

You need a machine or virtual machine set aside for this, with Ubuntu 26.04 and
`sudo`. The installer replaces `/etc/slurm`, and stops if it finds another Slurm
configuration there. 2 CPUs, 4 GB of memory and 10 GB of disk are enough.

```bash
git clone https://github.com/nguyenldavid/colabq
cd colabq
./slurm/install.sh
colabq login --file-keyring
```

Run it as yourself, not as root. You become the owner and Slurm's administrator.
Jobs from other users are refused, because Colab's terms don't allow giving
others access through your account.

To update, run `git pull` and `./slurm/install.sh` again. Queued jobs stay.

### In a virtual machine

`slurm/lxd/` has scripts for an [LXD](https://canonical.com/lxd) virtual machine
on a Linux host. Read them first: `host-setup.sh` needs `sudo`, installs LXD, adds
a private network and, if Docker is present, lets that network through Docker's
firewall.

```bash
sudo ./slurm/lxd/host-setup.sh
./slurm/lxd/create-vm.sh ~/.ssh/id_ed25519.pub
```

Names, addresses and sizes are variables at the top of each script. You can set
them in the environment. To reach the VM from another computer, add this to that
computer's `~/.ssh/config`, with your own values:

```
Host colab
  HostName 10.88.0.10
  ProxyJump myhost
  User me
```

To remove everything: `lxc delete --force colabq`, then
`sudo ./slurm/lxd/host-setup.sh --undo`.

## Use

```bash
cd ~/myproject
sbatch job.sh           # shows the worst-case cost, then asks
squeue                  # the last column says what a job is waiting for
scancel 12
colabq status           # squeue, plus your balance and any problem
colabq history
colabq shell --gpu t4
```

[Jobs](jobs.md) applies here too, with these differences:

| | Slurm edition |
|---|---|
| Account, partition | None needed. `--account` is ignored. The only partition is `colab`, the default, and other names are refused |
| `--time` | `squeue` shows 15 minutes more than you asked for, for setup and copying. Your script gets the time you asked for |
| `--mem`, `--cpus-per-task` | Accepted, but don't change the machine |
| `srun`, `salloc` | Refused outside a job, because they would run on this computer. Use `colabq shell` |
| Accepting the cost in scripts | `COLAB_APPROVE=1 sbatch job.sh` |
| `sacct` | Not available, as it needs a database. Use `colabq history` |
| After a restart during a job | Slurm records the job as failed. The results are still collected, but a lost machine is not retried |
| `--retries` | Slurm makes the job wait about 2 minutes before it can ask for another machine. Output is always added to the end of the file |
| `PREEMPTED` | Slurm says `FAILED`. `colabq show` and `colabq history` give the reason |
| `sbatch --test-only` | Shows the cost, but not the files |

Don't use `scontrol release` on a waiting job. Jobs are held on purpose until a
machine is granted.

## Moving a script from another cluster

1. Ask for one GPU of a type Colab has, for example `--gpus=a100:1`.
2. Remove `--partition`. `--account` can stay.
3. Replace `module load` with `pip install`, where something is missing.
4. Replace paths on the cluster's shared storage with your project folder,
   `/content/...`, or `--data` and `--save`.
5. Name the environment variables your script needs with `#COLAB --env`.

## Maintenance

```bash
journalctl -u colab-watcher -n 50       # what Colab answered
sudo systemctl restart colab-watcher    # safe while a job runs
```
