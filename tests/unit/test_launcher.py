import fcntl
import io
import json
import subprocess
import sys
import tarfile
import time
from unittest import mock

from helpers import Case, captured

from colabq import colab, config, launcher, sync
from colabq.backends import local
from colabq.vm_runner import MORE, Meter


def done(code=0, err=b""):
    return subprocess.CompletedProcess([], code, None, err)


class Quick(Meter):
    def end(self):
        self.draw()
        super().end()


class LauncherCase(Case):
    def setUp(self):
        base = self.folder()
        self.patch(config, "JOBS", base / "jobs")
        self.work = base / "work"
        self.work.mkdir()
        self.said = []
        self.patch(launcher, "say", self.said.append)
        self.patch(launcher, "POLL", 0.01)
        self.alive = self.patch(colab, "alive", mock.Mock(return_value=True))
        self.stop = self.patch(colab, "stop", mock.Mock(return_value=True))

    def job(self, **state):
        config.write_json(config.JOBS / "1/job.json", {
            "job": "1", "session": "colabq-1", "gpu": "T4", "stage": "granted", "minutes": 10,
            "offset": 0, "workdir": str(self.work), "granted": time.time(), "started": time.time(),
            **state})
        return launcher.Job(1)

    def saved(self):
        return config.read_json(config.JOBS / "1/job.json")


class SayBelowBar(Case):
    def test_starts_below_an_unfinished_bar(self):
        self.patch(launcher, "unfinished", True)
        with captured() as (out, _):
            launcher.say("a")
            launcher.say("b")
        self.assertEqual(out.text(), "\n[colab] a\n[colab] b\n")


class Connection(LauncherCase):
    def test_ssh_retries_and_rewinds(self):
        sent = []

        def ssh(name, command, stdin=None, stdout=None):
            sent.append(stdin.read())
            stdout.write(b"partial")
            return done(0 if len(sent) == 2 else 255, b"dropped")

        self.patch(colab, "ssh", ssh)
        out = io.BytesIO()
        self.job().ssh("x", stdin=io.BytesIO(b"data"), stdout=out)
        self.assertEqual(sent, [b"data", b"data"])
        self.assertEqual(out.getvalue(), b"partial")
        self.assertIn("ssh exit 255: dropped", (config.JOBS / "1/launcher.log").read_text())

    def test_ssh_calls_again_between_tries(self):
        order = []

        def ssh(name, command):
            order.append("ssh")
            return done(0 if order.count("ssh") == 3 else 1)

        self.patch(colab, "ssh", ssh)
        self.job().ssh("x", again=lambda: order.append("again"))
        self.assertEqual(order, ["ssh", "again", "ssh", "again", "ssh"])

    def test_ssh_gives_up(self):
        self.patch(colab, "ssh", mock.Mock(return_value=done(255, b"no route")))
        with self.assertRaisesRegex(RuntimeError, "no route"):
            self.job().ssh("x", tries=2)
        self.alive.return_value = False
        with self.assertRaises(launcher.Lost):
            self.job().ssh("x")

    def test_cancelled_job_runs_only_what_it_must(self):
        self.patch(colab, "ssh", mock.Mock(return_value=done()))
        job = self.job()
        job.on_term()
        with self.assertRaises(launcher.Cancelled):
            job.ssh("x")
        job.ssh("x", stoppable=False)

    def follow(self, script, seconds=5, **state):
        self.patch(colab, "ssh_argv", lambda *a: [sys.executable, "-c", script])
        job = self.job(**state)
        with captured() as (out, _):
            return job, job.follow(seconds), out.text()

    def test_follow_counts_what_arrived(self):
        job, over, text = self.follow("print('hello')", offset=3)
        self.assertTrue(over)
        self.assertEqual((text, self.saved()["offset"]), ("hello\n", 9))
        self.assertFalse(self.follow(f"raise SystemExit({MORE})")[1])

    def test_follow_after_a_broken_connection(self):
        self.assertFalse(self.follow("raise SystemExit(255)")[1])
        self.alive.return_value = False
        with self.assertRaises(launcher.Lost):
            self.follow("raise SystemExit(255)")

    def test_follow_does_not_hang(self):
        self.assertFalse(self.follow("import time; time.sleep(30)", seconds=-61)[1])

    def test_follow_ends_quietly_when_cancelled(self):
        self.patch(colab, "ssh_argv", lambda *a: [sys.executable, "-c", "raise SystemExit(1)"])
        job = self.job()
        job.cancelled = True
        with captured():
            self.assertFalse(job.follow(5))
        self.alive.assert_not_called()

    def test_on_term_drops_the_connection(self):
        job = self.job()
        job.child = mock.Mock()
        job.child.terminate.side_effect = ProcessLookupError
        job.on_term()
        self.assertTrue(job.cancelled)
        job.child.terminate.assert_called_once()


class Start(LauncherCase):
    def start(self, script, **env):
        sent = []

        def ssh(job, command, stdin=None, **kw):
            if stdin:
                stdin.seek(0)
                with tarfile.open(fileobj=stdin) as tar:
                    sent.append({m.name: tar.extractfile(m).read() for m in tar})
            return done()

        self.patch(launcher.Job, "ssh", ssh)
        self.patch(launcher.Job, "run_cell")
        self.env(SLURM_JOB_WORK_DIR=str(self.work), SLURM_JOB_ID="1", **env)
        job = self.job()
        job.start(script, ["a"])
        return sent

    def test_what_is_sent(self):
        (self.work / "main.py").write_text("x")
        self.patch(launcher.hub, "token", lambda: "tok")
        box, files = self.start(
            "#COLAB --env LR,MISSING\n#COLAB --save /content/o:hf://buckets/me/r/%j\ntrue\n",
            LR="1", OTHER_KEY="private")
        sent = json.loads(box["job.json"])
        self.assertEqual(sorted(box), ["bin/srun", "hf_token", "job.json", "script", "vm_runner.py"])
        self.assertEqual(box["hf_token"], b"tok")
        self.assertTrue(box["script"].startswith(b"#!/bin/bash\n"))
        self.assertEqual(sent["env"]["LR"], "1")
        self.assertNotIn("OTHER_KEY", sent["env"])
        self.assertEqual(sent["save"], [["/content/o", "hf://buckets/me/r/1"]])
        self.assertEqual(list(files), ["main.py"])
        self.assertTrue(any("MISSING" in x for x in self.said))
        self.assertEqual(self.saved()["stage"], "running")
        self.assertTrue((config.JOBS / "1/ready").exists())

    def test_what_a_retry_restores(self):
        for attempts, want in (([], False), ([{"granted": 1}], False), ([{"started": 1}, {}], True)):
            self.job(attempts=attempts)
            self.patch(self, "job", lambda: launcher.Job(1))
            box, *_ = self.start("true\n")
            self.assertEqual(json.loads(box["job.json"])["restore"], want)
            mock.patch.stopall()
            self.setUp()

    def test_revision(self):
        def git(*args):
            subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b", *args], cwd=self.work,
                           check=True, capture_output=True)
        self.assertEqual(launcher.revision(self.work), {})
        (self.work / "a").write_text("1")
        git("init")
        git("add", "a")
        git("commit", "-m", "x")
        (self.work / "slurm-1.out").write_text("")
        found = launcher.revision(self.work)
        self.assertRegex(found["commit"], "^[0-9a-f]{40}$")
        self.assertFalse(found["changed"])
        (self.work / "a").write_text("2")
        self.assertTrue(launcher.revision(self.work)["changed"])
        self.assertEqual(launcher.revision(self.work / "gone"), {})

    def test_cell_waits_only_for_scripts(self):
        popen = self.patch(launcher.subprocess, "Popen")
        for interactive in (False, True):
            self.job(interactive=interactive).run_cell()
            code = (config.JOBS / "1/cell.py").read_text()
            compile(code, "cell", "exec")
            self.assertEqual("p.wait()" in code, not interactive)
        self.assertIn("exec", popen.call_args.args[0])


class Waiting(LauncherCase):
    def setUp(self):
        super().setUp()
        self.ssh = self.patch(launcher.Job, "ssh", mock.Mock(return_value=done()))
        self.copy = self.patch(launcher.Job, "copy_back")

    def test_copies_back_until_the_end(self):
        self.patch(launcher.Job, "follow", mock.Mock(side_effect=[False, False, True]))
        self.copy.side_effect = [None, RuntimeError("busy")]
        self.job().wait()
        self.assertEqual(self.copy.call_count, 2)
        self.assertIn("copy back: busy", (config.JOBS / "1/launcher.log").read_text())

    def test_cancel_is_passed_on_once(self):
        self.patch(launcher.Job, "follow", mock.Mock(side_effect=[False, True]))
        job = self.job()
        job.cancelled = True
        job.wait()
        self.assertEqual(self.ssh.call_count, 1)
        self.assertTrue(self.ssh.call_args.args[0].endswith("cancel"))
        self.copy.assert_not_called()

    def test_machine_that_never_finishes(self):
        self.patch(launcher.Job, "follow", mock.Mock(return_value=False))
        self.job(started=time.time() - 3600).wait()
        self.assertIn("did not finish in time", self.said[-1])

    def test_shell_whose_machine_is_reclaimed(self):
        self.patch(launcher, "CHECK_EVERY", 0)
        self.alive.return_value = False
        with self.assertRaises(launcher.Lost):
            self.job(interactive=True, minutes=600).wait()

    def test_shell_ends_at_its_time_limit(self):
        self.patch(launcher.Job, "follow", mock.Mock(return_value=True))
        self.job(interactive=True, started=time.time() - 601).wait()


class Finish(LauncherCase):
    def finish(self, result, copy=None):
        def ssh(job, command, stdout=None, **kw):
            stdout.write(json.dumps(result).encode())

        self.patch(launcher.Job, "ssh", ssh)
        self.patch(launcher.Job, "copy_back", mock.Mock(side_effect=copy))
        return self.job().finish()

    def test_codes(self):
        fine = {"code": 0, "why": None, "saved": True}
        for result, copy, code, text in (
            (fine, None, 0, None),
            ({**fine, "code": 7}, None, 7, None),
            ({**fine, "why": "timeout"}, None, 1, "time limit of 10 min"),
            ({**fine, "saved": False}, None, 1, "--save upload failed"),
            (fine, sync.SyncError("bad"), 1, "Could not copy results back: bad"),
            (None, None, 1, "--save upload failed"),
        ):
            self.said.clear()
            self.assertEqual(self.finish(result, copy), code)
            if text:
                self.assertIn(text, self.said[-1])

    def test_large_files_are_fetched_last(self):
        fine = {"code": 0, "why": None, "saved": True}
        self.job(large=True, buckets=[["/content/o", "hf://buckets/me/r"]])
        self.patch(self, "job", lambda: launcher.Job(1))
        self.assertEqual(self.finish(fine), 0)
        self.assertEqual([c.kwargs.get("large", False) for c in launcher.Job.copy_back.call_args_list],
                         [False, True])
        self.assertIn("colabq fetch 1", self.said[-1])

    def test_software_is_recorded(self):
        self.finish({"code": 0, "why": None, "saved": True, "environment": {"python": "3"}})
        self.assertEqual(config.read_json(config.JOBS / "1/environment.json"), {"python": "3"})
        self.assertNotIn("environment", self.saved()["result"])
        self.finish({"code": 0, "why": None, "saved": True, "base": {"python": "3.1"}})
        for p in (config.JOBS / "1/base-environment.json", config.STATE / "base-env/T4.json"):
            self.assertEqual(config.read_json(p), {"python": "3.1"})
        self.assertNotIn("base", self.saved()["result"])

    def test_copy_back(self):
        def ssh(job, command, stdout=None, **kw):
            with tarfile.open(fileobj=stdout, mode="w:gz") as tar:
                for name, data in (("./meta", b'{"id": "77", "too_big": []}'), ("files/r", b"1")):
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))

        self.patch(launcher.Job, "ssh", ssh)
        self.job().copy_back()
        self.assertEqual((self.work / "r").read_text(), "1")
        self.assertEqual(self.saved()["pack"], "77")
        self.assertIn("r", config.read_json(config.JOBS / "1/known.json"))

    def test_transfers_are_drawn(self):
        self.patch(launcher, "Meter", lambda *a: Quick(*a))
        with captured() as (out, _), launcher.show("Uploading", lambda: 5, 10):
            time.sleep(0.01)
        self.assertRegex(out.text(), r"^\r\[colab\] Uploading:  50%\|█████     \| 5B/10B .*\n$")

    def test_close_gives_up_only_on_an_old_machine_it_cannot_ask_about(self):
        self.stop.return_value = False
        old, recent = time.time() - 25.1 * 3600, time.time() - 24.5 * 3600
        for granted, alive, stage in ((old, True, "stopping"), (recent, None, "stopping"),
                                      (old, None, "done")):
            self.alive.return_value = alive
            self.job(granted=granted).close()
            self.assertEqual(self.saved()["stage"], stage, (granted, alive))
        self.assertEqual(self.saved()["stopped"] - old, 24 * 3600)
        job = self.job(granted=old, seen=time.time(), retries=1)
        job.close()
        self.assertFalse(job.requeue())

    def test_close(self):
        self.job().close()
        self.assertEqual(self.saved()["stage"], "done")
        self.stop.return_value = False
        self.job().close()
        self.assertEqual(self.saved()["stage"], "stopping")
        self.assertIn("will retry", self.said[-1])


class Drive(LauncherCase):
    def drive(self, error=None, code=0):
        self.patch(launcher.Job, "wait", mock.Mock(side_effect=error))
        self.patch(launcher.Job, "finish", mock.Mock(return_value=code))
        begin = mock.Mock()
        result = launcher.drive(self.job(), begin)
        begin.assert_called_once()
        return result

    def test_the_machine_is_always_stopped(self):
        for error, code, want, why in (
            (None, 0, 0, None), (None, 5, 5, None), (launcher.Lost(), 0, 1, "lost"),
            (launcher.Cancelled(), 0, 1, None), (RuntimeError("no way in"), 0, 1, "no way in"),
        ):
            self.stop.reset_mock()
            self.assertEqual(self.drive(error, code), want)
            self.assertEqual(self.saved().get("why"), why)
            self.stop.assert_called_once()

    def lose(self, **state):
        """Lose the machine, and say whether the job went back in the queue."""
        self.requeue = self.patch(local, "requeue", mock.Mock(return_value=True))
        self.patch(launcher.Job, "wait", mock.Mock(side_effect=launcher.Lost))
        cancelled = state.pop("cancelled", False)
        job = self.job(**{"retries": 2, "granted": time.time() - 60, **state})
        job.cancelled = cancelled
        code = launcher.drive(job)
        self.assertEqual(code is None, self.requeue.called)
        return code

    def test_retry(self):
        self.assertIsNone(self.lose())
        self.requeue.assert_called_once_with("1", "lost its machine; retry 1 of 2")
        self.assertIsNone(self.lose(attempts=[{}]))
        self.assertIsNone(self.lose(result={"code": 0, "why": None}))
        self.assertEqual(self.saved()["stage"], "done")

    def test_retry_of_a_job_that_never_started(self):
        requeue = self.patch(local, "requeue", mock.Mock(return_value=True))
        for error, state, again in (
            (RuntimeError("no way in"), {}, True), (sync.SyncError("too big"), {}, False),
            (RuntimeError("no way in"), {"retries": 0}, False),
            (RuntimeError("no way in"), {"started": 1}, False),
        ):
            requeue.reset_mock()
            job = self.job(**{"retries": 1, "granted": time.time() - 60, **state})
            if "started" not in state:
                del job.state["started"]
            code = launcher.drive(job, mock.Mock(side_effect=error))
            self.assertEqual((code is None, requeue.called), (again, again), (error, state))
        requeue.reset_mock()
        job = self.job(retries=1, granted=time.time() - 60)
        del job.state["started"]
        launcher.drive(job, mock.Mock(side_effect=RuntimeError("x")))
        requeue.assert_called_once_with("1", "did not start; retry 1 of 1")

    def test_no_retry(self):
        long_ago = time.time() - 7200
        for state in (
            {"retries": 0}, {"attempts": [{}, {}]}, {"cancelled": True},
            {"result": {"code": 0, "why": "timeout"}}, {"started": long_ago, "seen": time.time()},
            {"granted": long_ago},
        ):
            self.assertEqual(self.lose(**state), 1, state)
        self.assertEqual(self.lose(result={"code": 7, "why": None}), 7)
        self.stop.return_value = False
        self.assertEqual(self.lose(), 1)

    def test_retry_that_is_refused(self):
        self.patch(launcher.Job, "wait", mock.Mock(side_effect=launcher.Lost))
        self.patch(local, "requeue", mock.Mock(return_value=False))
        self.assertEqual(launcher.drive(self.job(retries=1, granted=time.time())), 1)
        self.assertIn("Could not put the job back", self.said[-1])

    def test_recover(self):
        drive = self.patch(launcher, "drive", mock.Mock(return_value=0))
        job = self.job(stage="running")
        self.assertEqual(launcher.recover(job, True), 0)
        self.assertTrue(job.cancelled)
        drive.reset_mock()
        self.assertEqual(launcher.recover(self.job(stage="setup"), False), 1)
        drive.assert_not_called()
        self.stop.assert_called()

    def test_one_process_per_job(self):
        job = self.job()
        with launcher.locked(job) as mine:
            self.assertTrue(mine)
            with launcher.locked(job) as other:
                self.assertFalse(other)


class Main(LauncherCase):
    def setUp(self):
        super().setUp()
        self.patch(launcher.signal, "signal")
        self.drive = self.patch(launcher, "drive", mock.Mock(side_effect=self.begin))
        self.start = self.patch(launcher.Job, "start")
        self.finish = self.patch(local, "finish")

    def begin(self, job, begin=None):
        if begin:
            begin()
        return 4

    def main(self, *argv):
        self.patch(sys, "argv", ["launcher", *argv])
        return launcher.main()

    def test_no_machine(self):
        self.assertEqual(self.main("--local", "9"), 1)
        self.job(stage="done")
        self.assertEqual(self.main("--local", "1"), 1)

    def test_local(self):
        self.job()
        self.patch(local, "QUEUE", self.folder())
        config.write_json(local.QUEUE / "1.json", {"id": "1", "args": ["a"], "cancel": True})
        (local.QUEUE / "1.sh").write_text("true\n")
        self.assertEqual(self.main("--local", "1"), 4)
        self.start.assert_called_once_with("true\n", ["a"])
        self.finish.assert_called_once_with("1", 4, None, True)

    def test_slurm(self):
        self.job()
        script = self.folder() / "s"
        script.write_text("#!/bin/bash\nexec launcher\n#!/bin/sh\ntrue\n")
        self.patch(config, "BACKEND", "slurm")
        self.env(SLURM_JOB_ID="1")
        self.assertEqual(self.main(str(script), "x", "y"), 4)
        self.start.assert_called_once_with("#!/bin/sh\ntrue\n", ["x", "y"])
        self.finish.assert_not_called()

    def test_a_retried_job_is_not_finished(self):
        self.job(stage="running")
        self.drive.side_effect = None
        self.drive.return_value = None
        self.assertEqual(self.main("--recover", "1"), 1)
        self.finish.assert_not_called()

    def test_recover_leaves_a_busy_job_alone(self):
        job = self.job(stage="running")
        with open(job.dir / "lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.assertEqual(self.main("--recover", "1"), 0)
        self.assertEqual(self.main("--recover", "1", "--cancel"), 4)


class Say(Case):
    def test_say(self):
        with captured() as (out, _):
            launcher.say("hi")
        self.assertEqual(out.text(), "[colab] hi\n")
