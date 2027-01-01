"""End-to-end tests with a stand-in for Colab. They use no compute units.

By default they test the local queue. With COLABQ_BACKEND=slurm they test the
Slurm edition installed on this machine; stop colab-watcher first. Each test
starts its own watcher with short intervals, and the jobs run side by side.
"""
import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(tempfile.mkdtemp(prefix="colabq-test-", dir=Path.home()))
FAKE = ROOT / "fake"
STATE = ROOT / "state"
BIN = ROOT / "bin"
SECRET = "hf_testsecret123"
OTHER_SECRET = "sk_neversent456"
SLURM = os.environ.get("COLABQ_BACKEND") == "slurm"
SRC = HERE.parent / "src"
ENV = {
    **os.environ,
    "FAKE": str(FAKE), "COLABQ_COLAB": str(BIN / "colab"), "COLABQ_HF_BIN": str(BIN),
    "COLABQ_STATE": str(STATE), "COLABQ_SECRETS": str(ROOT / "secrets"),
    "COLABQ_REMOTE": str(FAKE / "machines/{session}/content"),
    "COLABQ_TICK": "0.3", "COLABQ_INTERVAL": "1", "COLABQ_WAIT": "0.1",
    "COLABQ_MAX_MACHINES": "8", "COLABQ_SYNC_EVERY": "2", "COLABQ_SAVE_EVERY": "2",
    "COLABQ_START_WAIT": "5",
    "PATH": f"{ROOT / 'path'}:{Path(sys.executable).parent}:{os.environ['PATH']}",
    "HF_ENDPOINT": "http://127.0.0.1:9",
    "COLAB_APPROVE": "1", "API_KEY": OTHER_SECRET,
    **({} if SLURM else {"PYTHONPATH": str(SRC)}),
}
watcher = None


def start_watcher():
    global watcher
    watcher = subprocess.Popen(
        [sys.executable, "-m", "colabq.watcher"], env=ENV,
        stdout=open(ROOT / "watcher.log", "a"), stderr=subprocess.STDOUT)


def setUpModule():
    for p in (FAKE / "machines", BIN, STATE, ROOT / "secrets", ROOT / "path", FAKE / "buckets"):
        p.mkdir(parents=True)
    shutil.copy(HERE / "fake_colab.py", BIN / "colab")
    shutil.copy(HERE / "fake_hf.py", BIN / "hf")
    (BIN / "python").write_text("#!/bin/sh\necho 1000\n")
    for p in BIN.iterdir():
        p.chmod(0o755)
    (ROOT / "path/hf").symlink_to(BIN / "hf")
    (ROOT / "path/uv").write_text("""#!/bin/sh
for last; do :; done
[ "$2" = compile ] && exit 0
grep -q broken "$last" && { echo "no such package"; exit 1; }
echo "uv $2 $last"
""")
    (ROOT / "path/uv").chmod(0o755)
    (ROOT / "secrets/settings.json").write_text(json.dumps({
        "hf": True, "notify_cmd": f'echo "$COLABQ_JOB_NAME $COLABQ_JOB_STATE" >> {ROOT}/notes'}))
    (FAKE / "token").write_text(SECRET)
    (FAKE / "answers").write_text("ok")
    (FAKE / "answers.G4").write_text("503\n503\nok")
    (FAKE / "answers.H100").write_text("503")
    start_watcher()


def holder(path):
    """Return the process holding a lock, 0 if it is not known yet, or None if it is free."""
    try:
        with open(path) as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return int(f.read() or 0)
    except (FileNotFoundError, ValueError):
        pass
    return None


def stop_everything():
    """Stop every process these tests started, also those colabq started by itself.

    `colabq submit` starts watchers that wait for the lock and take over when the
    first one ends. They outlived the tests, and kept the computer busy for days.
    """
    watcher.terminate()
    watcher.wait()
    end = time.time() + 30
    with open(STATE / "watcher.lock", "a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > end:
                    raise
                if pid := holder(STATE / "watcher.lock"):
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)
                time.sleep(0.1)
        for path in STATE.glob("jobs/*/lock"):
            if pid := holder(path):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
        subprocess.run(["pkill", "-KILL", "-f", str(ROOT)])
        (STATE / "watcher.lock").unlink()


def tearDownModule():
    if SLURM:
        subprocess.run(["scancel", "--me"])
        time.sleep(1)
    stop_everything()
    if "--keep" not in sys.argv and not os.environ.get("KEEP"):
        shutil.rmtree(ROOT, ignore_errors=True)


def colabq(*args, **kw):
    return subprocess.run([sys.executable, "-m", "colabq", *args], env=ENV,
                          capture_output=True, text=True, **kw)


def show(job):
    if not SLURM:
        f = STATE / "queue" / f"{job}.json"
        if not f.exists():
            return {}
        j = json.loads(f.read_text())
        return {"JobState": j["state"], "ExitCode": f"{j.get('code')}:0", "Comment": j["comment"]}
    out = subprocess.run(["scontrol", "show", "job", "-o", job], capture_output=True, text=True).stdout
    return dict(x.split("=", 1) for x in out.split() if "=" in x)


class Job:
    def __init__(self, name, body, *flags, gpu="T4", minutes=5, files=(), env=None, want=0):
        self.dir = ROOT / "work" / name
        self.dir.mkdir(parents=True)
        for f, text in dict(files).items():
            (self.dir / f).parent.mkdir(parents=True, exist_ok=True)
            (self.dir / f).write_text(text)
        (self.dir / "job.sh").write_text(
            f"#!/bin/bash\n#SBATCH --job-name={name}\n#COLAB --gpu {gpu}\n{body}\n")
        submit = ["sbatch"] if SLURM else [sys.executable, "-m", "colabq", "submit"]
        r = subprocess.run(
            [*submit, "--parsable", f"--time={minutes}", *flags, "job.sh"],
            cwd=self.dir, env={**ENV, **(env or {})}, capture_output=True, text=True,
            start_new_session=True)
        if r.returncode != want:
            raise AssertionError(f"sbatch exit {r.returncode}: {r.stderr}")
        self.id, self.err = r.stdout.strip(), r.stderr

    def out(self, task=None):
        p = self.dir / f"slurm-{self.id}{'' if task is None else f'_{task}'}.out"
        return p.read_text() if p.exists() else ""

    def wait(self, test, seconds=60):
        end = time.time() + seconds
        while time.time() < end:
            if test():
                return
            time.sleep(0.2)
        raise AssertionError(f"timed out; {show(self.id)}\n{self.out()}\n"
                             + (ROOT / "watcher.log").read_text()[-1500:])

    def state(self):
        return show(self.id).get("JobState")

    def done(self, seconds=60):
        self.wait(lambda: self.state() not in ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING"), seconds)
        return self.state(), show(self.id).get("ExitCode")

    def info(self):
        return json.loads((STATE / "jobs" / self.id / "job.json").read_text())

    def machine_gone(self):
        return not (FAKE / "machines" / f"colabq-{self.id}").exists()


def take(job):
    """Take a job's machine away, as Colab does, with everything on it."""
    box = FAKE / "machines" / f"colabq-{job.id}"
    subprocess.run(["pkill", "-9", "-f", f"{box}/content/_colabq/"])
    (FAKE / "gone").mkdir(exist_ok=True)
    box.rename(FAKE / "gone" / f"{job.id}.{time.time_ns()}")


class Scenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t0 = time.time()
        cls.basic = Job("basic", """
#COLAB --env LR
env | grep -c neversent; [ -e .env ] && echo ENV-FILE-SENT
echo "hello $LR $1 $SLURM_JOB_NAME"; echo "err" >&2
[ "$PWD" = "$SLURM_SUBMIT_DIR" ] && echo same-dir
srun python3 lib/m.py; mkdir -p results; echo 42 > results/r.txt; exit 7
""", "--error=logs/%x.err", files={"lib/m.py": "print('module')", ".env": f"K={OTHER_SECRET}"}, env={"LR": "0.1"})
        cls.data = Job("data", f"""
#COLAB --data hf://datasets/me/set:{ROOT}/dl
#COLAB --save {ROOT}/ckpt:hf://buckets/me/runs/%x-%j
cat {ROOT}/dl/data.txt; echo one > {ROOT}/ckpt/a; sleep 5; echo two > {ROOT}/ckpt/b
""")
        cls.large = Job("large", """
#COLAB --max-file 200M
python3 -c "
for name, mb in (('w.pt', 101), ('huge.pt', 201)):
    open(name, 'wb').truncate(mb * 2**20)"
""")
        cls.pip = Job("pip", "#COLAB --pip req.txt\necho script", files={"req.txt": "a"})
        cls.badpip = Job("badpip", "#COLAB --pip req.txt\necho SHOULD-NOT-RUN", files={"req.txt": "broken"})
        cls.noperm = Job("noperm", f"""
#COLAB --save {ROOT}/ck2:hf://buckets/me/readonly
echo SHOULD-NOT-RUN
""")
        cls.limit = Job("limit", "trap '' TERM; echo begun > part.txt; echo begun; sleep 300", minutes=1)
        cls.cancel = Job("cancel", "trap 'echo cleanup > c.txt; exit 0' TERM; echo begun; sleep 300 & wait")
        cls.drop = Job("drop", "for i in $(seq 1 40); do echo line$i; sleep 0.3; done")
        cls.bars = Job("bars", r"""
for i in 10 20 42; do printf '\rtrain: %s%%|####      | %s/100 [00:10<00:14,  4.0it/s]' $i $i; sleep 0.5; done
touch drawn; sleep 6; printf '\rtrain: 100%%|##########| 100/100 [00:25<00:00,  4.0it/s]\nend\n'
""")
        cls.array = Job("array", "echo task $SLURM_ARRAY_TASK_ID > t$SLURM_ARRAY_TASK_ID.txt", "--array=1-3")
        cls.after = Job("after", "date +%s.%N", f"--dependency=afterok:{cls.array.id}")
        cls.retry = Job("retry", "echo got it", gpu="G4")
        cls.never = Job("never", "true", gpu="H100")
        cls.resume = Job("resume", f"""
#COLAB --retries 2 --save {ROOT}/ck3:hf://buckets/me/runs/%x-%j
if [ -e {ROOT}/ck3/step ]; then
  echo "resumed at $(cat {ROOT}/ck3/step), restart $SLURM_RESTART_COUNT"; cat note.txt; exit 0
fi
echo 7 > {ROOT}/ck3/step; echo kept > note.txt; echo first; sleep 300
""")
        cls.lost_twice = Job("twice", "#COLAB --retries=1\necho run ${SLURM_RESTART_COUNT:-0}; sleep 300")
        cls.wrong = Job("wrong", "#COLAB --retries 2\necho once; exit 3")
        cls.seen = ""
        cls.watching = threading.Thread(target=cls.look, daemon=True)
        cls.watching.start()
        cls.losing = threading.Thread(target=cls.lose, daemon=True)
        cls.losing.start()

    @classmethod
    def look(cls):
        while "42%" not in cls.seen and cls.bars.state() in ("PENDING", "RUNNING"):
            cls.seen = colabq("status").stdout
            time.sleep(0.5)

    @classmethod
    def lose(cls):
        saved = FAKE / f"buckets/me/runs/resume-{cls.resume.id}"
        cls.resume.wait(lambda: (saved / "step").exists() and (cls.resume.dir / "note.txt").exists()
                        and "step" in (saved / ".colabq-files.json").read_text())
        take(cls.resume)
        shutil.rmtree(ROOT / "ck3")
        for n in "01":
            cls.lost_twice.wait(lambda n=n: f"run {n}" in cls.lost_twice.out(), 200)
            take(cls.lost_twice)

    def test_progress(self):
        j = self.bars
        self.assertEqual(j.done()[0], "COMPLETED", j.out())
        raw = (j.dir / f"slurm-{j.id}.out").read_bytes()
        self.assertEqual(raw.count(b"\rtrain: "), 4)
        if not SLURM:
            self.watching.join(60)
            self.assertIn("42%, 00:14 left", self.seen)
        shown = colabq("logs", j.id).stdout
        self.assertEqual(shown.count("train: "), 1, shown)
        self.assertIn("train: 100%|##########| 100/100 [00:25<00:00,  4.0it/s]\nend\n", shown)

    def test_resume_on_another_machine(self):
        j = self.resume
        self.assertEqual(j.done(200)[0], "COMPLETED", j.out())
        self.assertIn("first\n", j.out())
        self.assertIn("Waiting for another machine (retry 1 of 2)", j.out())
        self.assertIn("Restored 1 saved files", j.out())
        self.assertIn("resumed at 7, restart 1\nkept\n", j.out())
        self.assertNotIn("Warning", j.out())
        self.assertEqual([a["why"] for a in j.info()["attempts"]], ["lost"])
        shown = colabq("show", j.id).stdout
        self.assertRegex(shown, r"(?s)COMPLETED.*Python 3.* packages.*1 +T4 .*took the machine away\n2 +T4 ")

    def test_lost_more_often_than_allowed(self):
        j = self.lost_twice
        self.assertEqual(j.done(260)[0], "FAILED" if SLURM else "PREEMPTED")
        self.assertEqual([x for x in j.out().splitlines() if x.startswith("run")], ["run 0", "run 1"])
        self.assertRegex(colabq("history").stdout, rf"{j.id} +twice .*took the machine away")

    def test_a_failing_script_is_not_retried(self):
        self.assertEqual(self.wrong.done(), ("FAILED", "3:0"))
        self.assertEqual(self.wrong.out().count("once"), 1)
        self.assertNotIn("attempts", self.wrong.info())

    def test_test_only(self):
        folder = self.basic.dir
        r = subprocess.run([sys.executable, "-m", "colabq", "submit", "--test-only", "job.sh"], cwd=folder,
                           env={**ENV, "COLAB_APPROVE": "", "LR": "1"}, capture_output=True, text=True,
                           start_new_session=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Worst case", r.stdout + r.stderr)
        if not SLURM:
            self.assertIn("Nothing was submitted", r.stdout)

    def test_basic(self):
        j = self.basic
        self.assertEqual(j.done(), ("FAILED", "7:0"))
        out = j.out()
        self.assertIn("--error stays empty", j.err)
        self.assertNotIn("ENV-FILE-SENT", out)
        self.assertNotIn(OTHER_SECRET, out)
        self.assertIn("may hold secrets: .env", out)
        for text in ("hello 0.1  basic", "err", "same-dir", "module", "Colab machine stopped"):
            self.assertIn(text, out)
        self.assertEqual((j.dir / "results/r.txt").read_text(), "42\n")
        self.assertTrue(j.machine_gone())
        self.assertEqual(j.info()["stage"], "done")
        j.wait(lambda: "basic FAILED" in (ROOT / "notes").read_text(), 5)
        self.assertIn("basic RUNNING", (ROOT / "notes").read_text())
        self.assertTrue((STATE / "base-env/T4.json").exists())

    def test_data_and_save(self):
        self.assertEqual(self.data.done()[0], "COMPLETED", self.data.out())
        self.assertIn("me/set token=yes", self.data.out())
        saved = FAKE / f"buckets/me/runs/data-{self.data.id}"
        self.assertEqual(sorted(p.name for p in saved.iterdir()), [".colabq-files.json", "a", "b"])
        self.assertIn(f"colabq fetch {self.data.id}", self.data.out())
        r = colabq("fetch", self.data.id, cwd=self.data.dir)
        self.assertEqual(r.returncode, 0, r.stderr)
        got = self.data.dir / f"colabq-saved/{self.data.id}/ckpt"
        self.assertEqual({p.name: p.read_text() for p in got.iterdir()}, {"a": "one\n", "b": "two\n"})

    def test_large_files(self):
        big = 101 * 2**20
        self.assertEqual(self.large.done(90)[0], "COMPLETED", self.large.out())
        self.assertEqual((self.large.dir / "w.pt").stat().st_size, big)
        self.assertFalse((self.large.dir / "huge.pt").exists())
        self.assertIn("Not copied back, over 200 MB: huge.pt", self.large.out())

    def test_packages(self):
        self.assertEqual(self.pip.done()[0], "COMPLETED", self.pip.out())
        self.assertRegex(self.pip.out(), r"uv install req.txt\n\[colab\] Installed in \d+s\nscript\n")
        self.assertEqual(self.badpip.done()[0], "FAILED")
        self.assertIn("no such package\n[colab] Failed: could not install the packages in req.txt", self.badpip.out())
        self.assertNotIn("SHOULD-NOT-RUN", self.badpip.out())

    def test_bad_bucket_stops_before_the_script(self):
        self.assertEqual(self.noperm.done()[0], "FAILED")
        self.assertIn("bucket does not work", self.noperm.out())
        self.assertNotIn("SHOULD-NOT-RUN", self.noperm.out())

    def test_limit(self):
        """The script gets its full minute, then is stopped; results survive."""
        j = self.limit
        self.assertEqual(j.done(130)[0], "FAILED" if SLURM else "TIMEOUT")
        self.assertIn("Reached the time limit of 1 min", j.out())
        self.assertEqual((j.dir / "part.txt").read_text(), "begun\n")
        info = j.info()
        self.assertGreater(info["ended"] - info["started"], 58)
        self.assertTrue(j.machine_gone())

    def test_cancel_running(self):
        j = self.cancel
        j.wait(lambda: "begun" in j.out())
        (subprocess.run(["scancel", j.id]) if SLURM else colabq("cancel", j.id))
        j.wait(j.machine_gone)
        j.wait(lambda: (j.dir / "c.txt").exists())
        self.assertEqual(j.done()[0], "CANCELLED")

    def test_launcher_killed(self):
        """As after a reboot: the watcher collects results and stops the machine."""
        j = Job("killed", "echo before; sleep 8; echo after | tee k.txt")
        j.wait(lambda: "before" in j.out())
        os.kill(int((STATE / "jobs" / j.id / "lock").read_text()), signal.SIGKILL)
        j.wait(j.machine_gone)
        self.assertEqual((j.dir / "k.txt").read_text(), "after\n")
        self.assertEqual(j.out().count("before"), 1)
        self.assertIn("after", j.out())
        self.assertIn("launcher stopped early", j.out())
        if not SLURM:
            self.assertEqual(j.done()[0], "COMPLETED")

    def test_array_then_dependency(self):
        self.after.wait(lambda: self.after.state() == "COMPLETED", 90)
        for i in "123":
            self.assertEqual((self.array.dir / f"t{i}.txt").read_text(), f"task {i}\n")
        calls = [json.loads(x) for x in (FAKE / "calls").read_text().splitlines()]
        asked = [c[0] for c in calls if c[1] == "new" and c[2]["-s"] == f"colabq-{self.after.id}"]
        ended = max(json.loads(p.read_text()).get("ended", 0)
                    for p in STATE.glob("jobs/*/job.json")
                    if json.loads(p.read_text()).get("workdir") == str(self.array.dir))
        self.assertEqual(len(asked), 1)
        self.assertGreater(asked[0], ended)

    def test_retry_until_free(self):
        self.assertEqual(self.retry.done()[0], "COMPLETED")
        self.assertIn("got it", self.retry.out())
        self.assertEqual(self.retry.info()["gpu"], "G4")

    def test_waiting_uses_no_time_and_cancels(self):
        j = self.never
        j.wait(lambda: "H100" in show(j.id).get("Comment", ""))
        f = show(j.id)
        self.assertEqual(f["JobState"], "PENDING")
        if SLURM:
            self.assertEqual((f["RunTime"], f["TimeLimit"]), ("00:00:00", "00:20:00"))
        (subprocess.run(["scancel", j.id]) if SLURM else colabq("cancel", j.id))
        self.assertEqual(j.done()[0], "CANCELLED")

    def test_rejections(self):
        for flags, script_gpu, env, text in (
            ((), "T4", {"COLAB_APPROVE": ""}, "without a terminal"),
            (("--nodes=2",), "T4", {}, "one task on one"),
            (("--time=2-0",), "T4", {}, ""),
            ((), "V100", {}, "unknown GPU"),
        ):
            j = Job(f"rej{time.time_ns()}", "true", *flags, gpu=script_gpu, env=env, want=1)
            self.assertIn(text, j.err)
        if not SLURM:
            r = colabq("submit", "--gpu", "t4,l4", "--wrap", "true", cwd=Path.home())
            self.assertIn("project folder", r.stderr)
            return
        r = subprocess.run(["srun", "--gpus=t4:1", "hostname"], capture_output=True, text=True, timeout=10)
        self.assertIn("colabq shell", r.stderr)
        self.assertNotEqual(r.returncode, 0)
        r = subprocess.run(["sbatch", "--gpus=t4:1", "--wrap", "true"], cwd=Path.home(),
                           env=ENV, capture_output=True, text=True, start_new_session=True)
        self.assertIn("project folder", r.stderr)

    @unittest.skipUnless(SLURM, "Slurm only")
    def test_other_users_are_refused(self):
        """Colab's terms do not allow giving others access through your account."""
        r = subprocess.run(
            ["sudo", "-u", "nobody", "env", "COLAB_APPROVE=1", "sbatch", "--gpus=t4:1",
             "--comment=colab-ok:T4:60:0:0:1", "--wrap", "true"],
            cwd="/tmp", capture_output=True, text=True, start_new_session=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("only the owner", r.stderr)

    @unittest.skipUnless(SLURM, "Slurm only")
    def test_slurm_itself_refuses_other_users(self):
        """Also when they bypass the check inside sbatch."""
        conf = Path(tempfile.mkdtemp(prefix="colabq-conf-", dir="/tmp"))
        self.addCleanup(shutil.rmtree, conf)
        conf.chmod(0o755)
        text = Path("/etc/slurm/slurm.conf").read_text().replace("CliFilterPlugins=lua\n", "")
        (conf / "slurm.conf").write_text(text)
        r = subprocess.run(
            ["sudo", "-u", "nobody", "env", f"SLURM_CONF={conf}/slurm.conf", "sbatch",
             "--gpus=t4:1", "--comment=colab-ok:T4:60:0:0:1", "--wrap", "true"],
            cwd="/tmp", capture_output=True, text=True, start_new_session=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("only the owner", r.stderr)

    def test_runner_killed_on_the_machine(self):
        """It must end now, not at the time limit: the machine is being billed."""
        j = Job("oom", "echo begun; sleep 300")
        j.wait(lambda: "begun" in j.out())
        box = FAKE / "machines" / f"colabq-{j.id}/content/_colabq"
        os.kill(int((box / "started").read_text()), signal.SIGKILL)
        self.assertEqual(j.done(40)[0], "FAILED")
        self.assertIn("killed on the machine", j.out())
        j.wait(j.machine_gone)

    @unittest.skipIf(SLURM, "local only")
    def test_failed_dependency_and_commands(self):
        a = Job("fails", "exit 3")
        b = Job("never-runs", "echo NO", f"--dependency=afterok:{a.id}")
        self.assertEqual(a.done(), ("FAILED", "3:0"))
        self.assertEqual(b.done()[0], "CANCELLED")
        self.assertIn("did not end as required", show(b.id)["Comment"])
        self.assertIn("never-runs", colabq("history").stdout)
        self.assertIn("Colab machine stopped", colabq("logs", a.id).stdout)
        self.assertEqual(colabq("cancel", a.id).returncode, 1)

    @unittest.skipUnless(SLURM, "Slurm only")
    def test_unapproved_token_is_refused(self):
        """A script piped in can hide a dearer GPU from the price."""
        r = subprocess.run(["sbatch", "--gpus=t4:1", "--time=5"], cwd=ROOT / "work/basic", env=ENV,
                           input="#!/bin/bash\n#COLAB --gpu A100\ntrue\n",
                           capture_output=True, text=True, start_new_session=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("different request", r.stderr)


class Faults(unittest.TestCase):
    """These break the connection for every job, so they run after the rest."""

    def test_connection_lost(self):
        j = Job("lost2", "for i in $(seq 1 30); do echo line$i; sleep 0.3; done; echo x > x.txt")
        j.wait(lambda: "line3\n" in j.out())
        (FAKE / "down").touch()
        watcher.terminate(); watcher.wait()
        time.sleep(3)
        (FAKE / "down").unlink()
        start_watcher()
        self.assertEqual(j.done(90)[0], "COMPLETED", j.out())
        got = [x for x in j.out().splitlines() if x.startswith("line")]
        self.assertEqual(got, [f"line{i}" for i in range(1, 31)])
        self.assertTrue((j.dir / "x.txt").exists())
        calls = [json.loads(x) for x in (FAKE / "calls").read_text().splitlines()]
        self.assertEqual(sum(c[1] == "new" and c[2]["-s"] == f"colabq-{j.id}" for c in calls), 1)

    def test_connection_lost_at_the_start(self):
        (FAKE / "drop_exec").touch()
        j = Job("lost_start", "echo ran >> ran.txt")
        self.assertEqual(j.done()[0], "COMPLETED", j.out())
        self.assertFalse((FAKE / "drop_exec").exists())
        self.assertEqual((j.dir / "ran.txt").read_text(), "ran\n")
        calls = [json.loads(x) for x in (FAKE / "calls").read_text().splitlines()]
        execs = [c for c in calls if c[1] == "exec" and c[2]["-s"] == f"colabq-{j.id}"]
        self.assertEqual(len(execs), 2)

    def test_a_job_that_never_started_is_retried(self):
        (FAKE / "no_exec").touch()
        j = Job("unstarted", "#COLAB --retries 1\necho ran >> ran.txt")
        try:
            j.wait(lambda: "retry 1 of 1" in j.out(), 100)
        finally:
            (FAKE / "no_exec").unlink()
        self.assertEqual(j.done(200)[0], "COMPLETED", j.out())
        self.assertEqual((j.dir / "ran.txt").read_text(), "ran\n")
        self.assertIn("did not start", j.info()["attempts"][0]["why"])

    def test_machine_taken_away(self):
        j = Job("taken", "echo begun; echo 1 > p.txt; sleep 300")
        j.wait(lambda: (j.dir / "p.txt").exists())
        take(j)
        self.assertEqual(j.done()[0], "FAILED" if SLURM else "PREEMPTED")
        self.assertIn("took the machine away", j.out())

    def test_stop_is_retried(self):
        (FAKE / "stuck").touch()
        try:
            j = Job("stuck", "true")
            j.wait(lambda: "watcher will retry" in j.out())
            self.assertFalse(j.machine_gone())
        finally:
            (FAKE / "stuck").unlink()
        j.wait(j.machine_gone)


class ZLeftovers(unittest.TestCase):
    def test_nothing_left_over(self):
        self.assertEqual(list((FAKE / "machines").iterdir()), [])
        if not SLURM:
            watcher.wait(timeout=20)
        for p in [*ROOT.glob("work/*/slurm-*.out"), *STATE.glob("jobs/*/*"), FAKE / "calls",
                  ROOT / "watcher.log", *([Path("/var/log/slurm/slurmctld.log")] if SLURM else [])]:
            if p.is_file():
                self.assertNotIn(SECRET, p.read_text(errors="replace"), p)
                self.assertNotIn(OTHER_SECRET, p.read_text(errors="replace"), p)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--keep"])
