import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from unittest import mock

from helpers import Case, captured

from colabq import vm_runner as vm


class RunnerCase(Case):
    def setUp(self):
        self.box = self.folder()
        self.work = self.box / "work"
        self.work.mkdir()
        self.patch(vm, "HERE", self.box)
        self.patch(vm, "STOP_GRACE", 1)

    def runner(self, script="true", **job):
        (self.box / "job.json").write_text(json.dumps({
            "workdir": str(self.work), "ignore": [], "max_file": 100, "limit": 60, "args": [],
            "data": [], "save": [], "interactive": False, "env": {}, "release_after": 60, **job}))
        (self.box / "script").write_text(f"#!/bin/sh\n{script}\n")
        r = vm.Runner()
        self.addCleanup(r.log.close)
        return r

    def log(self):
        return (self.box / "log").read_text()


class Script(RunnerCase):
    def test_environment(self):
        self.env(TERM="xterm", MPLBACKEND="inline")
        (self.box / "hf_token").write_text("tok\n")
        r = self.runner('echo "$HF_TOKEN $LR $1 [$MPLBACKEND]"; pwd; exit 3', env={"LR": "2"}, args=["arg"])
        self.assertEqual(r.main(), (3, None, True))
        self.assertIn("tok 2 arg []", self.log())
        self.assertIn(str(self.work), self.log())

    def test_a_named_token_wins(self):
        (self.box / "hf_token").write_text("tok\n")
        self.assertEqual(self.runner(env={"HF_TOKEN": "mine"}).env["HF_TOKEN"], "mine")

    def test_time_limit_and_cancel(self):
        self.assertEqual(self.runner("sleep 30", limit=0).main()[1], "timeout")
        r = self.runner("sleep 30")
        (self.box / "cancel").touch()
        self.assertEqual(r.main(), (143, "cancelled", True))

    def test_a_script_that_ignores_the_signal_is_killed(self):
        r = self.runner("trap '' TERM; touch ready; while :; do sleep 0.1; done")
        self.patch(r, "told_to_stop", lambda: "timeout" if (self.work / "ready").exists() else None)
        self.assertEqual(r.main(), (128 + signal.SIGKILL, "timeout", True))

    def test_kill_when_already_gone(self):
        p = subprocess.Popen(["true"], start_new_session=True)
        p.wait()
        self.runner().kill(p)

    def test_shell_waits_for_cancel_or_time(self):
        self.assertEqual(self.runner(interactive=True, limit=0).main(), (0, "timeout", True))
        r = self.runner(interactive=True)
        (self.box / "cancel").touch()
        self.assertEqual(r.main(), (0, "cancelled", True))

    def test_machine(self):
        r = self.runner(want={"cpus": 9999, "mem_gb": 0})
        self.patch(vm.shutil, "which", lambda name: name)
        self.patch(vm.subprocess, "run", mock.Mock(return_value=mock.Mock(stdout="Tesla T4, 15360 MiB\n")))
        self.assertTrue(r.machine().startswith("Tesla T4, 15360 MiB, "))
        self.assertIn("asked for 9999 CPUs", self.log())
        self.patch(vm.os, "sysconf", mock.Mock(side_effect=ValueError))
        self.assertIn(" 0 GB memory", r.machine())


class Packages(RunnerCase):
    def tool(self, code):
        """Put a stand-in for uv first on the PATH."""
        bin_ = self.folder()
        (bin_ / "uv").write_text(f'#!/bin/sh\necho "uv $* in $PWD"; {code}\n')
        (bin_ / "uv").chmod(0o755)
        self.env(PATH=f"{bin_}:{os.environ['PATH']}")

    def test_installs_before_the_script(self):
        self.tool("true")
        self.assertEqual(self.runner("echo script", pip=["a.txt", "b.txt"]).main(), (0, None, True))
        self.assertRegex(self.log(), rf"uv pip install -q --system -r a.txt -r b.txt in {self.work}\n"
                                     r"\[colab\] Installed in \d+s\nscript\n$")

    def test_failure_and_cancel(self):
        self.tool("exit 1")
        with self.assertRaisesRegex(vm.Failed, "could not install the packages in a.txt"):
            self.runner(pip=["a.txt"]).main()
        self.tool("sleep 30")
        (self.box / "cancel").touch()
        self.assertEqual(self.runner(pip=["a.txt"]).main(), (1, "cancelled", True))

    def test_without_uv(self):
        self.patch(vm.shutil, "which", lambda name: None)
        r = self.runner(pip=["a.txt"])
        run = self.patch(r, "run", mock.Mock(return_value=(0, None)))
        r.install()
        self.assertEqual(run.call_args.args[0], [sys.executable, "-m", "pip", "install", "-q", "-r", "a.txt"])


class HuggingFace(RunnerCase):
    def tools(self, body, size="10"):
        bin_ = self.box / "tools"
        bin_.mkdir()
        (bin_ / "hf").write_text(f"#!/bin/sh\necho \"hf $*\"\n{body}\n")
        (bin_ / "python").write_text(f"#!/bin/sh\n{size if ' ' in size else 'echo ' + size}\n")
        for p in bin_.iterdir():
            p.chmod(0o755)
        self.env(COLABQ_HF_BIN=str(bin_))

    def test_fetch(self):
        self.tools("true")
        r = self.runner()
        for url, want in (
            ("hf://datasets/me/d@v1/sub", "hf download me/d -q --repo-type dataset --local-dir "
             f"{self.work} --revision v1 --include sub --include sub/*"),
            ("hf://models/me/m", f"hf download me/m -q --repo-type model --local-dir {self.work}"),
            ("hf://me/m", f"hf download me/m -q --repo-type model --local-dir {self.work}"),
            ("hf://buckets/me/b", f"hf buckets sync hf://buckets/me/b {self.work} -q"),
        ):
            self.assertIsNone(r.fetch(url, str(self.work)))
            self.assertIn(want + "\n", self.log())

    def test_download_is_drawn(self):
        self.tools(f"head -c 40960 /dev/zero > {self.work}/part; echo mid; sleep 1.2; echo last", size="81920")
        r = self.runner()
        real = vm.Meter

        def quick(*a):
            m = real(*a)
            m.next = 0
            return m

        self.patch(vm, "Meter", quick)
        r.fetch("hf://datasets/me/d", str(self.work))
        self.assertRegex(self.log(), r"\n\[colab\] Downloading: +\d+%\|.*\| 41kB/81\.9kB \[")
        self.assertRegex(self.log(), r"B/s\] *\nhf download .*\nmid\nlast\n\[colab\] Downloaded")
        out = self.box / "out"
        out.mkdir()
        (out / "a").write_bytes(b"x" * 1500)
        r.job["save"] = [[str(out), "hf://buckets/me/b"]]
        r.save(show=True)
        self.assertIn("\n[colab] Saving 1.5kB [00:00]", self.log())

    def test_own_lines_start_below_an_unfinished_bar(self):
        r = self.runner()
        r.log.write(b"\r 10%|")
        r.say("a")
        r.say("b")
        self.assertEqual(self.log(), "\n 10%|\n[colab] a\n[colab] b\n")

    def test_fetch_fails(self):
        self.tools("exit 1")
        with self.assertRaisesRegex(vm.Failed, "could not download"):
            self.runner().fetch("hf://datasets/me/d", str(self.work))

    def test_time_limit_during_a_download(self):
        self.tools("exec sleep 30")
        r = self.runner(data=[["hf://datasets/me/d", str(self.work)]], limit=0)
        self.assertEqual(r.main(), (1, "timeout", True))

    def test_too_big_or_unreadable(self):
        self.tools("true", size=str(10**18))
        with self.assertRaisesRegex(vm.Failed, "does not fit"):
            self.runner().fetch("hf://datasets/me/d", str(self.work))
        (self.box / "tools/python").write_text("#!/bin/sh\necho '401 Unauthorized' >&2; exit 1\n")
        with self.assertRaisesRegex(vm.Failed, "could not read me/d: 401 Unauthorized"):
            self.runner().fetch("hf://datasets/me/d", str(self.work))

    def test_save(self):
        self.tools("true")
        out = self.box / "out"
        r = self.runner("echo x", save=[[str(out), "hf://buckets/me/b"]])
        self.assertEqual(r.main(), (0, None, True))
        self.assertTrue(out.is_dir())
        self.assertEqual(self.log().count("hf buckets sync"), 3)

    def buckets(self):
        bucket = self.box / "bucket"
        self.tools(f'[ "$1 $2" = "buckets sync" ] || exit 2\n'
                   f'from=$(echo "$3" | sed "s#^hf://buckets/me/b#{bucket}#")\n'
                   f'to=$(echo "$4" | sed "s#^hf://buckets/me/b#{bucket}#")\n'
                   'mkdir -p "$to" && cp -R "$from/." "$to"')
        return bucket

    def test_restore(self):
        bucket, out = self.buckets(), self.box / "out"
        save = [[str(out), "hf://buckets/me/b"]]
        self.assertEqual(self.runner(f"mkdir {out}/a; echo 1 > {out}/a/x; echo 22 > {out}/y", save=save).main(),
                         (0, None, True))
        self.assertEqual(json.loads((bucket / vm.LIST).read_text()), {"a/x": 2, "y": 3})
        shutil.rmtree(out)
        again = {"save": save, "restore": True}
        self.assertEqual(self.runner(f"cat {out}/a/x", **again).main(), (0, None, True))
        self.assertIn(f"Restored 2 saved files to {out}", self.log())
        self.assertNotIn("Warning", self.log())
        self.assertFalse((out / vm.LIST).exists())
        shutil.rmtree(out)
        (bucket / "y").write_text("cut")
        (bucket / "a/x").unlink()
        (bucket / "y").write_text("cu")
        self.runner(**again).main()
        self.assertIn("Warning: a/x is missing after the last complete upload", self.log())
        self.assertIn("Warning: y is not the size it had after the last complete upload", self.log())

    def test_a_file_written_during_the_upload_is_not_listed(self):
        out = self.box / "out"
        out.mkdir()
        (out / "busy").write_text("1")
        self.tools(f'[ "$3" = {out} ] && echo more >> {out}/busy; true')
        r = self.runner(save=[[str(out), "hf://buckets/me/b"]])
        self.assertTrue(r.save())
        self.assertEqual(json.loads((self.box / "list" / vm.LIST).read_text()), {})

    def test_restore_that_fails_does_not_start_the_script(self):
        self.tools("exit 1")
        save = [[str(self.box / "o"), "hf://buckets/me/b"]]
        with self.assertRaisesRegex(vm.Failed, "could not download"):
            self.runner("echo STARTED", save=save, restore=True).main()
        self.assertNotIn("STARTED", self.log())
        (self.box / "tools/hf").write_text("#!/bin/sh\nexec sleep 30\n")
        self.assertEqual(self.runner(save=save, restore=True, limit=0).main(), (1, "timeout", True))

    def test_save_that_cannot_work(self):
        self.tools("exit 1")
        with self.assertRaisesRegex(vm.Failed, "job not started"):
            self.runner(save=[[str(self.box / "o"), "hf://buckets/me/b"]]).main()
        self.assertIn("Could not save", self.log())

    def test_save_loop(self):
        r = self.runner()
        done = threading.Event()
        self.patch(vm, "SAVE_EVERY", 0.01)
        self.patch(r, "save", mock.Mock(side_effect=done.set))
        r.save_loop(done)
        r.save.assert_called_once()

    def test_tools_are_installed_once_in_their_own_environment(self):
        self.env()
        os.environ.pop("COLABQ_HF_BIN", None)
        for uv in ("/bin/uv", None):
            self.patch(vm.shutil, "which", lambda name, uv=uv: uv)
            r = self.runner()
            run = self.patch(r, "run", mock.Mock(return_value=(0, None)))
            self.assertEqual(r.hf(), f"{self.box}/hf-env/bin/hf")
            r.hf("python")
            self.assertEqual(run.call_count, 2)
        r = self.runner()
        self.patch(r, "run", mock.Mock(return_value=(1, None)))
        with self.assertRaisesRegex(vm.Failed, "could not install"):
            r.hf()


class Run(RunnerCase):
    def setUp(self):
        super().setUp()
        self.release = self.patch(vm.subprocess, "Popen")

    def test_runs_once_and_records_the_end(self):
        self.runner()
        for error, want in (
            (None, {"code": 0, "why": None, "saved": True}),
            (vm.Failed("x"), {"code": 1, "why": "setup", "saved": True}),
            (KeyError("x"), {"code": 1, "why": "setup", "saved": True}),
        ):
            (self.box / "started").unlink(missing_ok=True)
            self.patch(vm.Runner, "main", mock.Mock(side_effect=error, return_value=(0, None, True)))
            vm.run()
            got = vm.load("exit.json")
            self.assertEqual(got.pop("environment")["python"], sys.version.split()[0])
            self.assertEqual(got, want)
        self.assertEqual(self.release.call_args.args[0][-1], "release")
        self.release.reset_mock()
        vm.run()
        self.release.assert_not_called()


class Environment(RunnerCase):
    def test_without_and_with_a_gpu(self):
        self.patch(vm.shutil, "which", lambda name: None)
        found = vm.environment()
        self.assertEqual((found["gpu"], found["driver"], found["cuda"]), (None, None, None))
        self.assertIn("google-colab-cli", found["packages"])
        for head in ("Driver Version: 580.1.2   CUDA Version: 13.0  |",
                     "Driver Version: 580.1.2   CUDA UMD Version: 13.0  |"):
            self.patch(vm, "nvidia_smi", lambda *a, head=head: "Tesla T4\n" if a else f"| {head}\n")
            found = vm.environment()
            self.assertEqual((found["gpu"], found["driver"], found["cuda"]), ("Tesla T4", "580.1.2", "13.0"))


class Ending(RunnerCase):
    def test_wait_started(self):
        self.patch(vm, "START_WAIT", 0.2)
        with self.assertRaises(SystemExit):
            vm.wait_started()
        (self.box / "started").touch()
        vm.wait_started()

    def test_over(self):
        self.assertFalse(vm.over())
        (self.box / "started").write_text("")
        self.assertFalse(vm.over())
        (self.box / "started").write_text(str(os.getpid()))
        self.assertFalse(vm.over())
        p = subprocess.Popen(["true"])
        p.wait()
        (self.box / "started").write_text(str(p.pid))
        self.assertTrue(vm.over())
        self.assertEqual(vm.load("exit.json")["code"], 137)
        self.assertIn("killed on the machine", self.log())
        self.assertTrue(vm.over())

    def test_release(self):
        self.runner(release_after=0.5)
        self.env(TBE_RUNTIME_ADDR="127.0.0.1:9")
        ended = []
        threading.Timer(0.3, lambda: (ended.append(time.time()), vm.store("exit.json", {"code": 0}))).start()
        connect = self.patch(vm.http.client, "HTTPConnection")
        with captured():
            vm.release()
        self.assertGreaterEqual(time.time() - ended[0], 0.45)
        connect.return_value.request.assert_called_once_with("POST", "/unassign")

    def follow(self, offset, seconds):
        with captured() as (out, _), self.assertRaises(SystemExit) as e:
            vm.follow(offset, seconds)
        return e.exception.code, out.text()

    def test_follow(self):
        self.assertEqual(self.follow(0, 0), (vm.MORE, ""))
        (self.box / "log").write_text("hello")
        self.assertEqual(self.follow(2, 0.6), (vm.MORE, "llo"))
        vm.store("exit.json", {"code": 0})
        self.assertEqual(self.follow(0, 60), (0, "hello"))
        self.assertTrue((self.box / "contact").exists())


class Files(RunnerCase):
    def test_ignored(self):
        for rel, pattern, want in (
            ("a/b.pyc", "*.pyc", True), ("data/x", "data/", True), ("a/data/x", "/data", False), ("data/x", "/data", True),
            ("data/raw/x", "data/raw", True), ("a/data/raw/x", "data/raw", False),
            ("src/a.py", "src/*.py", True), ("a.py", "*.pyc", False),
        ):
            self.assertEqual(vm.matcher((pattern,))(rel), want, (rel, pattern))

    def test_scan_skips_links(self):
        (self.work / "sub").mkdir()
        (self.work / "sub/f").write_text("x")
        (self.work / "link").symlink_to(self.work / "sub/f")
        (self.work / "dirlink").symlink_to(self.box)
        os.mkfifo(self.work / "pipe")
        self.assertEqual(list(vm.scan(self.work, [])), ["sub/f"])

    def test_a_file_that_cannot_be_read_is_left_out(self):
        self.runner()
        vm.baseline()
        (self.work / "secret").write_text("x")
        (self.work / "secret").chmod(0)
        (self.work / "good").write_text("y")
        with captured() as (out, _):
            vm.pack("")
        self.assertGreater(len(out.buffer.getvalue()), 0)
        if os.getuid():
            self.assertEqual(list(vm.load("pending.json")["files"]), ["good"])

    def test_what_vanishes_during_the_scan_is_left_out(self):
        gone = mock.MagicMock(path="/no/such/folder")
        gone.name = "gone"
        gone.is_dir.return_value = False
        gone.stat.side_effect = OSError
        entries = self.patch(vm.os, "scandir").return_value.__enter__
        entries.return_value = [gone]
        self.assertEqual(vm.scan(self.work, []), {})
        self.assertEqual(vm.scan("/no/such/folder", []), {})


class Commands(RunnerCase):
    def test_every_command(self):
        box = self.box / "_colabq"
        box.mkdir()
        runner = box / "vm_runner.py"
        runner.write_bytes(vm.__spec__.loader.get_data(vm.__file__))
        self.runner()
        (box / "job.json").write_text((self.box / "job.json").read_text())

        def run(*a):
            return subprocess.run([sys.executable, runner, *a], capture_output=True, text=True)

        self.assertEqual(run("baseline").returncode, 0)
        self.assertEqual(run("cancel").returncode, 0)
        self.assertTrue((box / "cancel").exists())
        self.assertEqual(run("follow", "0", "0").returncode, vm.MORE)
        self.assertEqual(run("result").stdout, "null\n")
