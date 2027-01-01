"""Ask Colab for machines for waiting jobs, and clean up after finished ones."""

import fcntl
import os
import random
import signal
import subprocess
import sys
import time

from . import backends, colab, config, cost
from .colab import Answer

INTERVAL = config.setting("interval", 180)
if not config.FAKE_COLAB:
    INTERVAL = max(INTERVAL, 120)
TICK = float(os.environ.get("COLABQ_TICK", "10"))
MAX_BACKOFF = 1800
MAX_PAUSE = 300
LOCK_WAIT = 15
START_WAIT = 300
MAX_RECOVER_WAIT = 300
BALANCE_AGE = 600

backend = backends.current()


def log(text):
    """Write a line with the time to the watcher's log."""
    print(f"{time.strftime('%F %T')} {text}", flush=True)


def early(due, longest):
    """Return whether it is too early to do something again.

    Args:
        due: When to do it, in seconds since the epoch.
        longest: The longest wait there can be. If more is left, the clock was set back.
    """
    return 0 < due - time.time() <= longest


class Watcher:
    """Matches waiting jobs with Colab machines.

    Attributes:
        status: What `colabq status` shows, kept in watcher.json.
        next_try: When Colab may be asked again, in seconds since the epoch.
        backoff: Seconds to wait after Colab refused, or 0.
        pause: Seconds to wait before checking again whether a pause is over.
        recovering: Job ID to the process that is cleaning up after it.
        tries: How often each clean-up was started, and when it may be again.
        measured: The machines whose price has been asked for.
        measured_at: When it was last asked for, in seconds since the epoch.
    """

    def __init__(self):
        """Pick up where the last watcher left off."""
        self.status = config.read_json(config.WATCHER, {})
        self.next_try = 0
        self.backoff = 0
        self.pause = 60
        self.recovering = {}
        self.tries = {}
        self.measured = set()
        self.measured_at = 0

    def report(self, **changes):
        """Update watcher.json.

        Args:
            **changes: The fields to set.
        """
        self.status.update(changes, next_try=self.next_try, updated=time.time())
        config.write_json(config.WATCHER, self.status)

    def machines(self):
        """List the records of jobs whose machine is not confirmed gone."""
        return cost.machines()

    def tend(self, state):
        """Recover or stop a machine whose job is no longer running.

        The wait doubles after each try, up to MAX_RECOVER_WAIT. Each one starts
        several processes, so a machine that will not stop would keep this computer busy.

        Args:
            state: The job's record.
        """
        job_id = state["job"]
        proc = self.recovering.get(job_id)
        if proc and proc.poll() is None:
            return
        now = backend.state(state["slurm_id"])
        if now is None:
            return
        if now in ("RUNNING", "COMPLETING", "CONFIGURING"):
            return
        if now == "PENDING" and time.time() - state["granted"] < START_WAIT:
            return
        cancelled = backend.cancelled(state["slurm_id"])
        key = (job_id, state["granted"], cancelled)
        count, due = self.tries.get(key, (0, 0))
        if early(due, MAX_RECOVER_WAIT):
            return
        wait = min(TICK * 2 ** min(count, 10), MAX_RECOVER_WAIT)
        self.tries[key] = (count + 1, time.time() + wait)
        if now == "PENDING":
            log(f"job {job_id} did not start; giving its machine back")
            backend.hold(state["slurm_id"])
        log(f"job {job_id} is {now} but its machine is not closed; cleaning up")
        argv = [sys.executable, "-m", "colabq.launcher", "--recover", job_id]
        if cancelled:
            argv.append("--cancel")
        try:
            out = open(state.get("stdout") or os.devnull, "a")
        except OSError:
            out = open(os.devnull, "a")
        with out:
            self.recovering[job_id] = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                start_new_session=True,
            )

    def paused(self):
        """Check whether asking is on hold. Resumes once the reason is gone."""
        why = self.status.get("paused")
        if not why:
            self.pause = 60
            return False
        if why == "orphan":
            seen = colab.sessions()
            if seen is not None and self.status.get("orphan") not in seen:
                self.report(paused=None, message=None)
                return False
        elif why == "sign in" and colab.usage():
            self.report(paused=None, message=None)
            return False
        self.next_try = time.time() + self.pause
        self.pause = min(self.pause * 2, MAX_PAUSE)
        return True

    def balance(self):
        """Return the balance, at most ten minutes old, or None if it is not known."""
        if time.time() - self.status.get("balance_at", 0) > BALANCE_AGE:
            found = colab.usage()
            if not found:
                return None
            self.report(balance=found["balance"], balance_at=time.time())
        return self.status.get("balance")

    def learn_rate(self, state):
        """Record the real price of a running machine, and the balance.

        Colab is asked once the machine has run for two minutes, then every
        BALANCE_AGE seconds. Each time starts the Colab CLI.

        Args:
            state: The job's record.
        """
        now, key = time.time(), (state["job"], state["granted"])
        fresh = key in self.measured and early(self.measured_at + BALANCE_AGE, BALANCE_AGE)
        if fresh or now - state["granted"] < 120:
            return
        self.measured.add(key)
        self.measured_at = now
        found = colab.usage()
        if not found:
            return
        self.report(balance=found["balance"], balance_at=now)
        if found["machines"] != 1 or not found["rate"]:
            return
        rates = config.read_json(config.RATES, {})
        rates[cost.rate_key(state["gpu"], state["high_mem"])] = found["rate"]
        config.write_json(config.RATES, rates)
        config.write_json(
            config.STATE / "measured" / f"{state['job']}.json", found
        )

    def round(self, jobs, room):
        """Try each wanted GPU once, for the oldest job that wants it.

        Args:
            jobs: The waiting jobs, oldest first.
            room: How many more machines may be started.
        """
        have = self.balance()
        if have is None:
            self.report(message="Could not read your Colab balance; not asking for a machine "
                        "(if this lasts, sign in again)")
            return
        if have <= 0:
            self.report(message="Your Colab balance is 0; jobs wait until you add compute units")
            return
        kept = cost.reserved(self.machines())
        before, asked = None, False
        tried, limited = {}, False
        for job in jobs:
            if room <= 0 or limited:
                break
            units, _ = cost.estimate(job["gpus"], job["minutes"], job["high_mem"])
            if units > have - kept:
                self.comment(job, f"needs {units:.1f} compute units, balance {have:.1f}"
                             + (f", {kept:.1f} kept for running jobs" if kept else ""))
                continue
            for gpu in list(job["gpus"]):
                kind = (gpu, job["high_mem"])
                if kind not in tried:
                    if not asked:
                        before, asked = colab.sessions(), True
                    result, out = colab.new(self.session(job), gpu, job["high_mem"])
                    log(f"job {job['id']}: {gpu}: {result}")
                    if result == Answer.GRANTED:
                        if self.grant(job, gpu):
                            room -= 1
                            kept += units
                        break
                    tried[kind] = result
                    if result == Answer.UNKNOWN:
                        log("unexpected answer:\n" + out[-1500:])
                        if self.check_orphan(before):
                            return
                    if result == Answer.SIGN_IN:
                        self.report(
                            paused="sign in", message="Colab sign-in needed: colabq login"
                        )
                        return
                    if result == Answer.LIMIT:
                        limited = True
                        break
                if tried[kind] == Answer.NOT_ENTITLED:
                    self.drop(job, gpu)
            else:
                if job["gpus"]:
                    self.comment(
                        job, f"{'/'.join(job['gpus'])} full at {time.strftime('%H:%M')}"
                    )
        if limited:
            self.backoff = min(max(self.backoff * 2, 300), MAX_BACKOFF)
            self.report(message=f"Colab refused (limit); waiting {self.backoff // 60} min")
        else:
            self.backoff = 0
            self.report(message=None)

    def session(self, job):
        """Return the name of a job's Colab session."""
        return f"colabq-{job['id']}"

    def comment(self, job, text):
        """Set the note shown next to a waiting job."""
        backend.comment(job["id"], text)

    def drop(self, job, gpu):
        """Stop asking for a GPU this account cannot have.

        Args:
            job: The job. It is cancelled if no other type is left.
            gpu: The type to drop.
        """
        job["gpus"].remove(gpu)
        if job["gpus"]:
            backend.set_gpus(job)
        else:
            self.comment(job, f"cancelled: this account cannot use {gpu}")
            backend.cancel(job["id"])

    def check_orphan(self, before):
        """After an unclear answer, look for a machine nobody is tracking.

        Args:
            before: The machines there were before, as from `colab.sessions`.

        Returns:
            True if there is one. The queue is then paused.
        """
        after = colab.sessions()
        if after is None or before is None:
            return False
        extra = [e for e, n in after.items() if n == "?" and e not in before]
        if extra:
            self.report(
                paused="orphan", orphan=extra[0],
                message=f"Colab may have started an untracked machine ({extra[0]}). "
                "Stop it at colab.research.google.com (Manage sessions)",
            )
        return bool(extra)

    def grant(self, job, gpu):
        """Hand a new machine to its job and let the job start.

        Args:
            job: The job.
            gpu: The type of the machine.

        Returns:
            False if the job is no longer waiting. The machine is then stopped later.
        """
        about = backend.about(job["id"])
        state = {
            "job": about["id"] or job["id"], "slurm_id": job["id"], "stage": "granted",
            "session": self.session(job), "gpu": gpu, "high_mem": job["high_mem"],
            "minutes": job["minutes"], "granted": time.time(), "offset": 0,
            "stdout": about["stdout"], "retries": job.get("retries", 0),
        }
        path = config.JOBS / state["job"] / "job.json"
        last = config.read_json(path, {})
        if last.get("stdout") == state["stdout"] and "granted" in last:
            state["attempts"] = [*last.pop("attempts", []), last]
        config.write_json(path, state)
        if backend.state(job["id"]) != "PENDING":
            log(f"job {job['id']} went away; giving its machine back")
            return False
        final = backend.split(job["id"])
        if final != state["job"]:
            state["job"] = final
            config.write_json(config.JOBS / final / "job.json", state)
            path.unlink()
        self.comment(job, f"on Colab {gpu}")
        error = backend.release(job["id"])
        if error:
            log(f"could not start job {job['id']}: {error}")
        return True

    def tick(self):
        """Look after the machines there are, then ask for more if it is time."""
        most = int(config.setting("max_machines", 1))
        machines = self.machines()
        for state in machines:
            self.tend(state)
            if state["stage"] == "running":
                self.learn_rate(state)
        if early(self.next_try, 1.3 * max(MAX_BACKOFF, INTERVAL)) or len(machines) >= most:
            return
        if self.paused():
            return
        jobs = backend.held_jobs()
        if not jobs:
            return
        self.round(jobs, most - len(machines))
        wait = self.backoff or INTERVAL
        self.next_try = time.time() + wait * random.uniform(1, 1.3)


def only_one():
    """Make sure that a single watcher runs.

    Returns:
        A lock held for as long as this process lives, or None if another has it.
    """
    config.private_dir(config.STATE)
    f = open(config.STATE / "watcher.lock", "a")
    give_up = time.time() + LOCK_WAIT
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            f.truncate(0)
            f.write(str(os.getpid()))
            f.flush()
            return f
        except BlockingIOError:
            if time.time() > give_up:
                return None
            time.sleep(0.5)


def abandoned(lock):
    """Return whether the state folder was deleted or replaced under this process.

    Args:
        lock: The lock from `only_one`.
    """
    try:
        now = (config.STATE / "watcher.lock").stat()
    except FileNotFoundError:
        return True
    return not os.path.samestat(now, os.fstat(lock.fileno()))


def main():
    """Run until stopped, until the state folder is gone or, without Slurm, until idle."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    lock = only_one()
    if not lock:
        return
    watcher = Watcher()
    while not abandoned(lock):
        try:
            watcher.tick()
            watcher.report()
            if config.BACKEND == "local" and not backend.busy() and not watcher.machines():
                return
        except Exception as e:
            log(f"error: {type(e).__name__}: {e}")
        time.sleep(TICK)


if __name__ == "__main__":
    main()
