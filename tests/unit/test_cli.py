import fcntl
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import helpers
from helpers import SRC, Case, captured, ctrl_c, meanwhile, printed

from colabq import __version__, cli, colab, config, cost, hub, sync
from colabq import directives as d
from colabq.backends import local, slurm


class CliCase(Case):
    def setUp(self):
        base = self.folder()
        for name, path in (("STATE", base), ("JOBS", base / "jobs"), ("WATCHER", base / "watcher.json"),
                           ("RATES", base / "rates.json"), ("SETTINGS", base / "settings.json")):
            self.patch(config, name, path)
        self.patch(local, "QUEUE", base / "queue")
        self.patch(colab, "usage", mock.Mock(return_value={"balance": 50.0, "rate": 0, "machines": 0}))
        self.watch = self.patch(local, "start_watcher")
        self.preflight = self.patch(local.preflight, "check", mock.Mock(return_value=[]))
        self.patch(cli, "POLL", 0.02)
        # A shell starts background commands, such as CI's, with Ctrl-C ignored.
        self.addCleanup(signal.signal, signal.SIGINT,
                        signal.signal(signal.SIGINT, signal.default_int_handler))
        self.work = base / "project"
        self.work.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.work)

    def run_(self, *argv):
        self.patch(sys, "argv", ["colabq", *argv])
        with captured() as (out, err):
            code = cli.main()
        self.out, self.err = out.text(), err.text()
        return code

    def submit(self, *argv, script="true\n"):
        (self.work / "job.sh").write_text("#!/bin/sh\n" + script)
        self.assertEqual(self.run_("submit", "-y", "--parsable", "--gpu", "t4", *argv, "job.sh"), 0, self.err)
        return self.out.strip()


class Submit(CliCase):
    def test_ways_to_submit(self):
        self.assertEqual(self.submit(), "1")
        self.assertEqual(self.run_("submit", "-y", "--gpu=t4", "--wrap", "echo hi"), 0)
        self.assertEqual(self.out, "Submitted job 2\n")
        self.assertEqual((local.QUEUE / "2.sh").read_text(), "#!/bin/sh\necho hi\n")
        self.patch(sys, "stdin", io.StringIO("#!/bin/sh\n#COLAB --gpu L4\ntrue\n"))
        self.env(COLAB_APPROVE="1")
        self.assertEqual(self.run_("submit"), 0)
        self.assertEqual(local.read("3")["gpus"], ["L4"])
        self.assertEqual(self.watch.call_count, 3)

    def test_help_and_version(self):
        self.assertEqual(self.run_("submit", "--help"), 0)
        self.assertIn("usage: colabq submit", self.out)
        with self.assertRaises(SystemExit):
            self.run_("--version")
        r = subprocess.run([sys.executable, "-m", "colabq", "--version"], capture_output=True,
                           text=True, env={**os.environ, "PYTHONPATH": str(SRC)})
        self.assertEqual(r.stdout.strip(), __version__)

    def test_test_only(self):
        (self.work / ".env").write_text("K=1")
        (self.work / "a.py").write_text("x" * 100_000)
        (self.work / "s.sh").write_text("#!/bin/sh\n#COLAB --gpu T4 --retries 1\ntrue\n")
        self.assertEqual(self.run_("submit", "--test-only", "s.sh"), 0)
        for text in ("up to 2 attempts", "Would copy 2 files (0.1 MB)", "may hold secrets: .env",
                     "Nothing was submitted"):
            self.assertIn(text, self.out)
        self.assertEqual(local.jobs(), [])
        self.watch.assert_not_called()
        self.patch(sync, "MAX_TOTAL", 10)
        self.assertEqual(self.run_("submit", "--test-only", "s.sh"), 1)
        self.assertIn("the limit is 1 GB", self.err)

    def test_preflight(self):
        self.preflight.return_value = ["Perhaps a syntax error"]
        self.submit()
        self.assertIn("\n  Perhaps a syntax error\n", self.err)
        self.run_("submit", "--test-only", "--gpu", "t4", "job.sh")
        self.assertIn("\n  Perhaps a syntax error\n", self.out)
        self.preflight.side_effect = d.BadRequest("no such data")
        self.assertEqual(self.run_("submit", "-y", "--gpu", "t4", "job.sh"), 1)
        self.assertIn("no such data", self.err)
        self.assertEqual([j["id"] for j in local.jobs()], ["1"])

    def test_note_about_large_files(self):
        for script, noted in (("true\n", True), ("#COLAB --max-file 2G\n", False),
                              ("#COLAB --save /content/o:hf://buckets/me/r\n", False)):
            self.submit(script=script)
            self.assertEqual("Files over 100 MB are not copied back" in self.err, noted)

    def test_refusals(self):
        (self.work / "s.sh").write_text("true\n")
        (self.work / "env.sh").write_text("#COLAB --env NOT_SET_HERE\ntrue\n")
        (self.work / "bad.sh").write_text("#SBATCH job.sh\ntrue\n")
        many = f"--array=0-{local.MAX_ARRAY}"
        for argv, text in (
            ((), "give a script"), (("s.sh",), "name a GPU"), (("--gpus=x:1", "s.sh"), "unknown GPU"),
            (("--gpu=t4", "--nodes=2", "s.sh"), "one Colab machine"),
            (("--gpu=t4", "--time=2-0", "s.sh"), "24 hours"),
            (("--gpu=t4", "--chdir=nope", "s.sh"), "no such folder"),
            (("--gpu=t4", "env.sh"), "NOT_SET_HERE"), (("--gpu=t4", "bad.sh"), "cannot read"),
            (("--gpu=t4", many, "s.sh"), "tasks at most"), (("--gpu=t4", "missing.sh"), "No such file"),
            (("--gpu=t4", "--dependency=afterok:99", "s.sh"), "there is no job 99"),
            (("--gpu=t4", "--dependency=afterok", "s.sh"), "use afterok"),
            (("--time",), "needs a value"),
        ):
            self.patch(sys, "stdin", mock.Mock(isatty=lambda: True))
            self.assertEqual(self.run_("submit", "-y", *argv), 1, argv)
            self.assertIn(text, self.err)
        self.assertEqual(local.jobs(), [])

    def test_declined(self):
        self.patch(cost, "approve", lambda *a, **k: False)
        (self.work / "s.sh").write_text("true\n")
        self.assertEqual(self.run_("submit", "--gpu=t4", "s.sh"), 1)
        self.assertEqual(local.jobs(), [])

    def test_notes_about_ignored_options(self):
        (self.work / "s.sh").write_text("#SBATCH --mem=4G\ntrue\n")
        self.run_("submit", "-y", "--gpu=t4", "-A", "lab", "--error=e", "--", "s.sh")
        self.assertIn("Ignored here: --account, --mem", self.err)
        self.assertIn("--error stays empty", self.err)

    def test_slurm_hands_over(self):
        self.patch(cli, "SLURM", True)
        run = self.patch(cli.os, "execvp", mock.Mock(side_effect=SystemExit))
        with self.assertRaises(SystemExit):
            self.run_("submit", "job.sh")
        run.assert_called_once_with("sbatch", ["sbatch", "job.sh"])


class Look(CliCase):
    def test_status(self):
        self.run_("status")
        self.assertIn("No jobs waiting", self.out)
        self.watch.assert_not_called()
        for _ in range(3):
            self.submit()
        self.watch.reset_mock()
        local.update("1", state="COMPLETED")
        local.update("2", state="RUNNING", started=time.time() - 3700)
        config.write_json(config.WATCHER, {"message": "Your Colab balance is 0", "balance": 0.0})
        self.run_("status")
        self.assertIn("Your Colab balance is 0\nBalance: 0.0", self.out)
        self.assertRegex(self.out, r"2 +job.sh +RUNNING +1:01:4\d +1:00:00")
        self.assertNotIn("COMPLETED", self.out)
        self.watch.assert_called_once()

    def test_cancel(self):
        self.submit("--array=1-2")
        self.assertEqual(self.run_("cancel", "1"), 0)
        self.assertEqual(self.out, "Cancelled 1_1, 1_2\n")
        self.assertEqual(self.run_("cancel", "1", "x"), 1)
        self.submit()
        self.submit()
        self.watch.reset_mock()
        self.assertEqual(self.run_("cancel", "2"), 0)
        self.watch.assert_called_once()

    def test_logs(self):
        self.assertEqual(self.run_("logs", "9"), 1)
        self.submit()
        self.run_("logs", "1")
        self.assertIn("No output yet: job 1 is PENDING", self.err)
        (self.work / "slurm-1.out").write_text("one\n")

        def more():
            with open(self.work / "slurm-1.out", "a") as f:
                f.write("two\n")
            local.update("1", state="COMPLETED")

        meanwhile((lambda: "one" in printed(), more))
        self.assertEqual(self.run_("logs", "1", "-f"), 0)
        self.assertEqual(self.out, "one\ntwo\n")
        local.update("1", state="PENDING")
        meanwhile((lambda: "two" in printed(), ctrl_c))
        self.assertEqual(self.run_("logs", "1", "-f"), 130)

    def test_logs_tidies_bars(self):
        self.submit()
        out = self.work / "slurm-1.out"
        out.write_bytes(b"a\n\r 10%|# |\r 20%|## |")
        self.run_("logs", "1")
        self.assertEqual(self.out, "a\n 20%|## |")

        def add(data):
            with out.open("ab") as f:
                f.write(data)

        early = []
        meanwhile(
            (printed, lambda: (early.append(printed()), add(b"\r 30%|### |\nb\n"))),
            (lambda: "b\n" in printed(), lambda: local.update("1", state="COMPLETED")),
        )
        self.run_("logs", "1", "-f")
        self.assertEqual(early, ["a\n"])
        self.assertEqual(self.out, "a\n 30%|### |\nb\n")

    def terminal(self, *argv):
        with mock.patch.object(helpers.Output, "isatty", lambda s: True):
            return self.run_(*argv)

    def test_logs_live(self):
        self.submit()
        config.write_json(config.WATCHER, {"next_try": time.time() + 125})
        out = self.work / "slurm-1.out"

        def add():
            with out.open("ab") as f:
                f.write(b"\r 30%|")

        def begin():
            (self.work / "o").write_bytes(b"\r 10%|\r 20%|")
            (self.work / "o").rename(out)

        meanwhile(
            (lambda: "Waiting for" in printed("stderr"), begin),
            (lambda: "20%" in printed(), add),
            (lambda: "30%" in printed(), lambda: local.update("1", state="COMPLETED")),
        )
        self.assertEqual(self.terminal("logs", "1", "-f"), 0)
        self.assertRegex(self.err, r"Waiting for 00:0\d \| waiting for a Colab machine \| next try in 02:0")
        self.assertIn("\x1b[K", self.err)
        self.assertEqual(self.out, " 20%|\r 30%|")
        self.terminal("logs", "1")
        self.assertEqual(self.out, " 30%|\n")

    def test_how_far(self):
        out = self.work / "o"
        out.write_text("\rx: 50%|#| 1/2 [01:00<01:00, 1s/it]")
        now = time.time()
        for record, want in (
            ({}, "50%, 01:00 left"), ({"stage": "granted"}, "starting"),
            ({"stage": "running", "started": now, "minutes": 5}, "50%, 01:00 left"),
            ({"stage": "running", "started": now - 270, "minutes": 5},
             "50%, 01:00 left, may pass its time limit"),
            ({"stage": "stopping"}, "stopping the machine"),
        ):
            self.assertEqual(cli.how_far(record, out), want)
        self.assertEqual(cli.how_far({"stage": "setup"}, self.work / "none"), "setting up")

    def test_no_estimate_from_the_first_steps(self):
        out = self.work / "o"
        out.write_text("\rx:   0%| | 1/28140 [00:01<9:41:16, 1.2s/it]")
        record = {"stage": "running", "started": time.time(), "minutes": 5}
        self.assertEqual(cli.how_far(record, out), "0%")

    def test_status_watch(self):
        self.assertEqual(self.run_("status", "-w"), 1)
        self.assertIn("needs a terminal", self.err)
        self.submit()
        self.watch.reset_mock()
        config.write_json(config.WATCHER, {"next_try": time.time() + 125})
        meanwhile((lambda: printed().count("\x1b[H") > 2,
                   lambda: local.update("1", state="COMPLETED")))
        self.assertEqual(self.terminal("status", "-w"), 0)
        screens = self.out.count("\x1b[H")
        self.assertGreater(screens, 2)
        self.assertIn("Next try in 02:0", self.out)
        self.assertIn("No jobs waiting", self.out)
        self.assertLess(self.watch.call_count, screens)
        self.submit()
        meanwhile((lambda: "PENDING" in printed(), ctrl_c))
        self.assertEqual(self.terminal("status", "-w"), 0)
        self.patch(cli, "SLURM", True)
        self.assertEqual(self.terminal("status", "-w"), 1)
        self.assertIn("local queue only", self.err)

    def test_show_a_running_job(self):
        self.submit()
        local.update("1", state="RUNNING")
        (self.work / "slurm-1.out").write_text("Epoch 3/10\n")
        config.write_json(config.JOBS / "1/job.json", {
            "stage": "running", "gpu": "T4", "high_mem": False, "granted": time.time(),
            "started": time.time() - 60, "minutes": 60})
        self.run_("show", "1")
        self.assertRegex(self.out, r"Progress: +epoch 3/10\nTime: +0:01:0\d of 1:00:00\n")

    def test_burn_rate(self):
        config.write_json(config.WATCHER, {"balance": 24.0})
        for i, stage in enumerate(("running", "setup", "done")):
            config.write_json(config.JOBS / f"{i}/job.json", {"gpu": "T4", "high_mem": False, "stage": stage})
        self.run_("status")
        self.assertIn("In use: 2.4 per hour; the balance lasts about 10 hours", self.out)

    def test_show(self):
        self.assertEqual(self.run_("show", "1"), 1)
        self.submit()
        self.assertEqual(self.run_("show", "1"), 0)
        self.assertEqual(self.out, "Job:       1 (job.sh)\nState:     PENDING: waiting for a Colab machine\n"
                         f"Folder:    {self.work}\nOutput:    {self.work}/slurm-1.out\n")
        local.update("1", state="RUNNING")
        local.finish("1", 1, "lost")
        lost = {"gpu": "T4", "high_mem": False, "granted": 0, "started": 60, "ended": 660, "stopped": 720,
                "why": "lost"}
        config.write_json(config.JOBS / "1/job.json",
                          {**lost, "gpu": "X9", "commit": "abc", "changed": True, "attempts": [lost]})
        config.write_json(config.JOBS / "1/environment.json",
                          {"python": "3.13", "cuda": "13.0", "driver": None, "packages": {"a": "1"}})
        self.run_("show", "1")
        for text in ("PREEMPTED: Colab took the machine away", "abc with uncommitted changes",
                     "Python 3.13, CUDA 13.0, 1 packages", "environment.json"):
            self.assertIn(text, self.out)
        self.assertRegex(self.out, r"1 +T4 +\S+ \S+ +0:10:00 +12m +0\.24 +Colab took")
        self.assertRegex(self.out, r"2 +X9 +\S+ \S+ +0:10:00 +12m +- +Colab took")
        local.update("1", state="CANCELLED", comment="")
        self.run_("show", "1")
        self.assertIn("State:     CANCELLED\n", self.out)
        self.submit("--array=1-2")
        self.run_("show", "2")
        self.assertRegex(self.out, r"(?s)2_1 .*\n\nJob: +2_2 ")

    def fetch(self, *argv, size=5, code=0):
        """Run `colabq fetch` with an hf that saves one file."""
        ran = []

        def run(argv, **kw):
            ran.append(argv)
            if "--dry-run" in argv:
                plan = {"type": "operation", "action": "download", "path": "a", "size": size}
                return subprocess.CompletedProcess(argv, code, '{"type": "header"}\n' + json.dumps(plan))
            (Path(argv[4]) / "a").write_text("12345")
            (Path(argv[4]) / ".colabq-files.json").write_text(json.dumps(self.listed))
            return subprocess.CompletedProcess(argv, 0)

        self.patch(hub, "command", lambda: "hf")
        self.patch(cli.subprocess, "run", run)
        result = self.run_("fetch", *argv)
        return result, ran

    def record(self, job_id, *buckets):
        config.write_json(config.JOBS / job_id / "job.json", {"buckets": buckets})

    def test_changed_packages(self):
        old = {"packages": {"numpy": "2.4", "torch": "2.14", "gone": "1", "same": "1"}}
        new = {"packages": {"numpy": "1.26", "torch": "2.14", "same": "1", "extra": "3"}}
        self.assertEqual(cli.changed(old, new), "numpy 2.4 -> 1.26, gone 1 -> removed; 1 added")
        self.assertEqual(cli.changed(old, old), "")
        self.assertEqual(cli.changed(None, new), "")
        many = {"packages": {str(i): "1" for i in range(9)}}
        self.assertTrue(cli.changed(many, {"packages": {}}).endswith("4 more"))

    def test_fetch(self):
        self.listed = {"a": 5}
        self.record("1", ["/content/ckpt", "hf://buckets/me/r/1"])
        code, ran = self.fetch("1")
        self.assertEqual((code, len(ran)), (0, 2), self.err)
        self.assertEqual((self.work / "colabq-saved/1/ckpt/a").read_text(), "12345")
        self.assertFalse((self.work / "colabq-saved/1/ckpt/.colabq-files.json").exists())
        self.assertIn("5B to download", self.out)
        self.assertEqual(self.fetch("1", "here")[0], 0)
        self.assertTrue((self.work / "here/ckpt/a").exists())
        self.listed = {"a": 9, "b": 1}
        self.assertEqual(self.fetch("1")[0], 1)
        self.assertIn("a is not the size it had", self.err)
        self.assertIn("b is missing", self.err)

    def test_fetch_an_array_and_folders_of_the_same_name(self):
        self.listed = {}
        self.record("2_10", ["/content/a/out", "hf://buckets/me/r/x"], ["/content/b/out", "hf://buckets/me/r/y"])
        self.record("2_9", ["/content/out", "hf://buckets/me/r/z"])
        self.record("22", ["/content/no", "hf://buckets/me/r/no"])
        self.assertEqual(self.fetch("2", "all")[0], 0)
        self.assertEqual(sorted(str(p.relative_to(self.work)) for p in self.work.rglob("a")),
                         ["all/2_10/content-a-out/a", "all/2_10/content-b-out/a", "all/2_9/out/a"])

    def test_fetch_refuses(self):
        self.listed = {}
        self.record("1", ["/content/ckpt", "hf://buckets/me/r/1"])
        code, ran = self.fetch("1", size=10**18)
        self.assertEqual((code, len(ran)), (1, 1))
        self.assertIn("Not enough disk space", self.err)
        self.assertEqual(self.fetch("1", code=1)[0], 1)
        self.assertIn("Could not read hf://buckets/me/r/1", self.err)
        for job_id in ("7", "../1", "*"):
            self.assertEqual(self.fetch(job_id)[0], 1)
            self.assertIn("uploaded nothing", self.err)
        self.patch(hub, "command", lambda: None)
        self.assertEqual(self.run_("fetch", "1"), 1)
        self.assertIn(hub.INSTALL, self.err)

    def test_history(self):
        self.submit()
        self.submit()
        local.update("1", state="RUNNING")
        local.finish("1", 0)
        local.cancel("2")
        config.write_json(config.JOBS / "1/job.json",
                          {"gpu": "T4", "high_mem": False, "granted": 1000, "stopped": 4600,
                           "started": 1030, "ended": 4570, "attempts": [
                               {"gpu": "T4", "high_mem": False, "granted": 0, "stopped": 1800}]})
        self.run_("history")
        self.assertRegex(self.out, r"1 +job.sh +COMPLETED +0 +T4 +0:59:00 +90m +1\.80 +\d{4}-\S+ \S+\n")
        self.assertRegex(self.out, r"2 +job.sh +CANCELLED +- +- +- +- +\d{4}-\S+ \S+\n")
        self.run_("history", "-n", "1")
        self.assertNotIn("COMPLETED", self.out)

    def test_slurm(self):
        self.patch(cli, "SLURM", True)
        run = self.patch(cli.subprocess, "run", mock.Mock(return_value=mock.Mock(returncode=0)))
        self.run_("status")
        self.assertIn("The watcher is not running", self.out)
        self.assertEqual(run.call_args.args[0], ["squeue"])
        self.run_("cancel", "3", "4")
        self.assertEqual(run.call_args.args[0], ["scancel", "3", "4"])
        log = self.work / "jobcomp.log"
        self.patch(cli, "Path", lambda p: log)
        self.assertEqual(list(cli.slurm_history()), [])
        log.write_text("JobId=5 Name=x JobState=PENDING ExitCode=0:0 EndTime=2026-01-01T09:00:00 \n"
                       "JobId=5 Name=x JobState=FAILED ExitCode=1:0 EndTime=2026-01-01T10:00:00 \n")
        self.run_("history")
        self.assertRegex(self.out, r"5 +x +FAILED +1:0 .* 2026-01-01 10:00:00")
        self.assertNotIn("PENDING", self.out)
        self.patch(slurm, "show", lambda i: {})
        config.write_json(config.JOBS / "5/job.json", {
            "gpu": "X9", "high_mem": False, "granted": 0, "workdir": "/w", "why": "lost"})
        self.assertEqual(self.run_("show", "5"), 0)
        self.assertRegex(self.out, r"State: +FAILED: Colab took the machine away\nFolder: +/w\n")
        self.assertEqual(self.run_("show", "6"), 1)


class Shell(CliCase):
    def setUp(self):
        super().setUp()
        self.patch(cli.signal, "signal")
        self.cancel = self.patch(local, "cancel")

    def ready(self, job="1"):
        (config.JOBS / job).mkdir(parents=True)
        (config.JOBS / job / "ready").touch()
        config.write_json(config.JOBS / job / "job.json", {"session": "colabq-1"})

    def test_opens_and_always_cancels(self):
        self.ready()
        self.patch(colab, "ssh_argv", lambda name: ["ssh", name])
        run = self.patch(cli.subprocess, "run")
        self.assertEqual(self.run_("shell", "-y", "--gpu", "A100:1", "--high-mem"), 0)
        self.assertEqual(run.call_args.args[0], ["ssh", "colabq-1"])
        self.assertEqual((local.read("1")["gpus"], local.read("1")["high_mem"]), (["A100"], True))
        self.assertIn("--interactive", (local.QUEUE / "1.sh").read_text())
        self.cancel.assert_called_once_with("1")

    def test_job_that_ends_first(self):
        self.patch(local, "state", mock.Mock(side_effect=["PENDING", "FAILED"]))
        self.assertEqual(self.run_("shell", "-y"), 1)
        self.assertIn("Job 1 ended: FAILED", self.out)

    def test_ctrl_c_while_waiting(self):
        self.patch(local, "state", mock.Mock(side_effect=KeyboardInterrupt))
        self.assertEqual(self.run_("shell", "-y"), 0)
        self.cancel.assert_called_once_with("1")

    def test_declined(self):
        self.patch(cost, "approve", lambda *a, **k: False)
        self.assertEqual(self.run_("shell"), 1)
        self.cancel.assert_not_called()

    def test_slurm_submission(self):
        self.patch(cli, "SLURM", True)
        run = self.patch(cli.subprocess, "run", mock.Mock(return_value=mock.Mock(returncode=0, stdout="8\n")))
        a = mock.Mock(time="5", yes=True)
        self.assertEqual(cli.shell_job("#!/bin/sh\n", a, self.work), "8")
        self.assertEqual(run.call_args.kwargs["env"]["COLAB_APPROVE"], "1")
        run.return_value.returncode = 1
        self.assertIsNone(cli.shell_job("#!/bin/sh\n", a, self.work))


class SetUp(CliCase):
    def setUp(self):
        super().setUp()
        self.patch(config, "SETTINGS", self.work / "settings.json")
        self.patch(cli.subprocess, "run")
        self.patch(colab, "ssh_key")
        self.hub = self.patch(hub, "login", mock.Mock(return_value=True))
        self.answer = self.patch(cli, "input", mock.Mock(return_value="y"), create=True)
        self.patch(sys, "stdin", mock.Mock(isatty=lambda: True))

    def test_login(self):
        self.assertEqual(self.run_("login", "--adc"), 0)
        self.assertEqual(json.loads(config.SETTINGS.read_text()), {"auth": "adc"})
        self.hub.assert_called_once()
        self.assertIn("Balance: 50.0", self.out)

    def test_hugging_face_is_optional(self):
        self.answer.return_value = ""
        self.assertEqual(self.run_("login"), 0)
        self.hub.assert_not_called()
        self.answer.reset_mock()
        self.patch(sys, "stdin", mock.Mock(isatty=lambda: False))
        self.assertEqual(self.run_("login"), 0)
        self.answer.assert_not_called()
        self.hub.assert_not_called()

    def test_hugging_face_only(self):
        self.assertEqual(self.run_("login", "--hf-only"), 0)
        self.answer.assert_not_called()
        self.assertNotIn("Balance", self.out)
        self.hub.return_value = False
        self.assertEqual(self.run_("login", "--hf-only"), 1)
        self.assertIn("did not finish", self.err)

    def test_missing_package_and_failed_sign_in(self):
        self.patch(cli.importlib.util, "find_spec", lambda name: None)
        self.assertEqual(self.run_("login", "--file-keyring"), 1)
        self.assertIn("needs one more package", self.err)
        colab.usage.return_value = None
        self.patch(cli.platform, "system", lambda: "Linux")
        self.assertEqual(self.run_("login"), 1)
        self.assertIn("use: colabq login --file-keyring", self.err)

    def test_doctor(self):
        config.write_json(config.WATCHER, {"message": "waiting"})
        self.assertEqual(self.run_("doctor"), 0)
        self.assertIn("Queue: waiting", self.out)
        colab.usage.return_value = None
        self.assertEqual(self.run_("doctor"), 1)
        self.assertIn("FAIL Signed in to Colab\n       Run: colabq login", self.out)


class Queue(CliCase):
    def test_odd_ids_and_wrong_states(self):
        self.assertIsNone(local.read("../x"))
        self.assertEqual(local.state("7"), "GONE")
        self.assertFalse(local.update("7", state="RUNNING"))
        self.submit()
        self.assertFalse(local.update("1", ("RUNNING",), comment="x"))
        self.assertEqual(local.about("1")["stdout"], str(self.work / "slurm-1.out"))
        self.assertFalse(local.cancelled("1"))
        self.assertIsNone(local.hold("1"))
        self.assertEqual(local.split("1"), "1")
        local.set_gpus({"id": "1", "gpus": ["L4"]})
        self.assertEqual(local.read("1")["gpus"], ["L4"])

    def test_held_jobs(self):
        self.submit("--array=1-2%1")
        self.submit("--dependency=afterok:1")
        self.submit("--dependency=afternotok:1")
        self.assertEqual([j["id"] for j in local.held_jobs()], ["1_1", "1_2"])
        self.assertEqual(local.read("2")["comment"], "waiting for job 1")
        local.update("1_1", state="RUNNING", started=time.time())
        self.assertEqual(local.held_jobs(), [])
        self.assertIn("other tasks", local.read("1_2")["comment"])
        for i in ("1_1", "1_2"):
            local.update(i, state="COMPLETED")
        self.assertEqual([j["id"] for j in local.held_jobs()], ["2"])
        self.assertEqual(local.read("3")["state"], "CANCELLED")

    def test_release(self):
        self.submit("--output=logs/%x.out")
        popen = self.patch(local.subprocess, "Popen")
        self.assertIsNone(local.release("1"))
        self.assertEqual(popen.call_args.args[0][-2:], ["--local", "1"])
        self.assertTrue((self.work / "logs/job.sh.out").exists())
        self.assertEqual(local.release("1"), "the job is no longer waiting")
        popen.return_value.poll.return_value = 0
        local.held_jobs()
        self.assertEqual(local.children, [])
        self.submit()
        popen.side_effect = OSError("no memory")
        self.assertEqual(local.release("2"), "no memory")
        self.assertEqual(local.read("2")["state"], "FAILED")

    def test_requeue(self):
        self.submit()
        self.assertFalse(local.requeue("1", "again"))
        local.update("1", state="RUNNING", started=5.0)
        self.assertTrue(local.requeue("1", "again"))
        job = local.read("1")
        self.assertEqual((job["state"], job["comment"], job["started"]), ("PENDING", "again", None))
        (self.work / "slurm-1.out").write_text("first\n")
        popen = self.patch(local.subprocess, "Popen")
        self.assertIsNone(local.release("1"))
        self.assertEqual(popen.call_args.kwargs["env"]["SLURM_RESTART_COUNT"], "1")
        self.assertEqual((self.work / "slurm-1.out").read_text(), "first\n")
        local.update("1", cancel=True)
        self.assertFalse(local.requeue("1", "again"))
        local.update("1", state="PENDING")
        self.assertEqual(local.held_jobs(), [])
        self.assertEqual(local.read("1")["state"], "CANCELLED")

    def test_running_job_without_a_launcher_is_dead(self):
        self.submit()
        local.update("1", state="RUNNING", started=time.time())
        self.assertEqual(local.state("1"), "RUNNING")
        local.update("1", started=time.time() - 3600)
        self.assertEqual(local.state("1"), "DEAD")

    def test_cancel_reaches_the_launcher(self):
        self.submit()
        local.update("1", state="RUNNING", started=time.time())
        self.patch(local, "launcher_pid", lambda i: 4321)
        kill = self.patch(local.os, "kill", mock.Mock(side_effect=ProcessLookupError))
        self.assertEqual(local.cancel("1"), ["1"])
        kill.assert_called_once_with(4321, signal.SIGTERM)
        self.assertTrue(local.cancelled("1"))

    def test_launcher_pid(self):
        folder = config.JOBS / "1"
        folder.mkdir(parents=True)
        self.assertIsNone(local.launcher_pid("1"))
        code = ("import fcntl, os, sys, time\nf = open(sys.argv[1], 'w')\n"
                "fcntl.flock(f, fcntl.LOCK_EX)\nf.write(str(os.getpid()))\nf.flush()\n"
                "print('ready', flush=True)\ntime.sleep(30)\n")
        p = subprocess.Popen([sys.executable, "-c", code, str(folder / "lock")], stdout=subprocess.PIPE)
        self.addCleanup(p.stdout.close)
        p.stdout.readline()
        self.assertEqual(local.launcher_pid("1"), p.pid)
        p.kill()
        p.wait()
        self.assertIsNone(local.launcher_pid("1"))

    def test_finish(self):
        for code, why, was_cancelled, want in (
            (0, None, False, "COMPLETED"), (1, "x", False, "FAILED"), (1, "lost", False, "PREEMPTED"),
            (143, "timeout", False, "TIMEOUT"), (143, "cancelled", True, "CANCELLED"),
        ):
            i = self.submit()
            local.update(i, state="RUNNING")
            local.finish(i, code, why, was_cancelled)
            self.assertEqual(local.read(i)["state"], want)


class StartWatcher(Case):
    def test_starts_detached(self):
        self.patch(config, "STATE", self.folder())
        popen = self.patch(local.subprocess, "Popen")
        local.start_watcher()
        self.assertEqual(popen.call_args.args[0][-1], "colabq.watcher")
        self.assertTrue(popen.call_args.kwargs["start_new_session"])


class Watched(CliCase):
    def test_status_and_cancel_start_a_watcher_only_if_there_is_none(self):
        self.submit()
        self.submit()
        self.watch.reset_mock()
        self.assertFalse(local.watched())
        self.run_("status")
        self.watch.assert_called_once()
        with open(config.STATE / "watcher.lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.assertTrue(local.watched())
            self.run_("status")
            self.run_("cancel", "1")
            self.watch.assert_called_once()
        self.assertFalse(local.watched())


class Tty(io.BytesIO):
    def __init__(self, answer):
        super().__init__()
        self.answer = answer

    def readline(self):
        return self.answer


class Approve(CliCase):
    def ask(self, answer, *a, **k):
        tty = Tty(answer)
        with captured() as (_, err), mock.patch("builtins.open", mock.Mock(return_value=tty)), \
                mock.patch.object(tty, "close"):
            return cost.approve(*a, **k), tty.getvalue().decode(), err.text()

    def test_question(self):
        yes, text, _ = self.ask(b"Y\n", (["A100", "H100"], 3000, True, 2, 1))
        self.assertTrue(yes)
        self.assertIn("A100 or H100 (high memory), up to 3000 min, 2 tasks, up to 2 attempts", text)
        self.assertIn("at 7.52 per hour", text)
        self.assertIn("Rate unknown for: H100", text)
        self.assertIn("more than your balance", text)
        no, _, err = self.ask(b"\n", (["CPU"], 5))
        self.assertFalse(no)
        self.assertIn("Not submitted", err)
        self.assertIn("under 0.1", self.ask(b"y", (["CPU"], 5))[1])

    def test_balance(self):
        config.write_json(config.WATCHER, {"balance": 3.0, "balance_at": time.time()})
        self.assertEqual(cost.balance(), 3.0)
        config.write_json(config.WATCHER, {"balance": 3.0, "balance_at": 0})
        self.assertEqual(cost.balance(), 50.0)
        colab.usage.return_value = None
        self.assertIsNone(cost.balance())

    def filter(self, options):
        self.patch(sys, "argv", ["cost", options if isinstance(options, str) else json.dumps(options)])
        self.env(COLAB_APPROVE="1")
        with captured() as (out, err):
            return cost.main(), out.text(), err.text()

    def test_slurm_filter(self):
        (self.work / "job.sh").write_text("#COLAB --gpu A100,L4\n#COLAB --high-mem\ntrue\n")
        code, out, err = self.filter({"argv": ["job.sh"], "chdir": str(self.work), "time": "10",
                                      "array": "1-3", "output": "logs/%j.out", "error": "%j/e"})
        self.assertEqual((code, out), (0, "colab-ok:A100,L4:10:1:0:3\n"))
        self.assertIn("--error stays empty", err)
        self.assertTrue((self.work / "logs").is_dir())
        os.chdir("/")
        self.assertEqual(self.filter({"argv": ["job.sh"], "chdir": str(self.work)})[0], 0)
        for bad in ("{", {"argv": ["nope.sh"]}, {"gpus": "v100:1"}):
            self.assertEqual(self.filter(bad)[0], 1)

    def test_other_users_are_refused(self):
        self.patch(cost.os, "getuid", lambda: -1)
        code, _, err = self.filter({"gpus": "t4:1"})
        self.assertEqual(code, 1)
        self.assertIn("only the owner", err)


class Directives(Case):
    def test_flags_and_values(self):
        o = d.parse_script("#COLAB --high-mem --interactive --gpu=cpu\n#COLAB --env A,B\n")
        self.assertEqual((o["high_mem"], o["interactive"], o["gpus"], o["env"]), (True, True, ["CPU"], ["A", "B"]))
        self.assertEqual(d.parse_script("#COLAB --retries=3\n")["retries"], 3)
        for bad in ("--env 1X", "--env A=1", "--gpu\n#COLAB T4", "--retries 6", "--retries -1",
                    "--retries 1 --interactive"):
            with self.assertRaises(d.BadRequest):
                d.parse_script(f"#COLAB {bad}\n")

    def test_times_and_arrays_that_cannot_be_read(self):
        for bad in ("x", "0", "1:2:3:4"):
            with self.assertRaises(d.BadRequest):
                d.minutes(bad)
        for bad in ("a", "5-1", "1-x"):
            with self.assertRaises(d.BadRequest):
                d.array_tasks(bad)
        self.assertIsNone(d.sbatch_gpu({"gres": "none"}))
        self.assertEqual(slurm.fields("A=1 B="), {"A": "1", "B": ""})
