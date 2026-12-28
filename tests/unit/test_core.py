"""Requests, prices, answers from Colab, and copying files."""
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from helpers import SRC, TMP

from colabq import cli, colab, config, cost, launcher, sync, watcher
from colabq import directives as d
from colabq.backends import local, slurm


class Directives(unittest.TestCase):
    def test_script(self):
        o = d.parse_script(
            "#!/bin/bash\n#SBATCH --time=1\n#COLAB --gpu a100,L4   # fallback\n"
            "#COLAB --data hf://datasets/me/x:/content/data\n"
            "#COLAB --save /content/o:hf://buckets/me/r/%x-%j\n\necho\n#COLAB --gpu T4\n")
        self.assertEqual(o["gpus"], ["A100", "L4"])
        self.assertEqual(o["data"], [["hf://datasets/me/x", "/content/data"]])
        self.assertEqual(o["save"], [["/content/o", "hf://buckets/me/r/%x-%j"]])

    def test_bad(self):
        for line in ("--gpu V100", "--gpus A100", "--data /x:/y", "--save /x:/y",
                     "--gpu", "--gpu T4,T4"):
            with self.assertRaises(d.BadRequest, msg=line):
                d.parse_script("#COLAB " + line)

    def test_pip(self):
        self.assertEqual(d.parse_script("#COLAB --pip ./a.txt --pip=b/c.txt")["pip"], ["a.txt", "b/c.txt"])
        for bad in ("/a.txt", "../a.txt", "a/../../b", "~/a.txt", "=", "-e"):
            with self.assertRaisesRegex(d.BadRequest, "a file in your folder"):
                d.parse_script(f"#COLAB --pip={bad.strip('=')}")

    def test_max_file(self):
        self.assertEqual(d.parse_script("true")["max_file"], 100 * 2**20)
        for text, want in (("500M", 500 * 2**20), ("2G", 2**31), ("1.5gb", 3 * 2**29)):
            self.assertEqual(d.parse_script(f"#COLAB --max-file {text}")["max_file"], want)
        for text in ("2", "6G", "0G", "-1G", "big"):
            with self.assertRaises(d.BadRequest, msg=text):
                d.parse_script(f"#COLAB --max-file {text}")

    def test_minutes(self):
        for text, want in {"5": 5, "90:00": 90, "0:30": 1, "4:00:00": 240,
                           "1-0": 1440, "1-2:30": 1590, None: 60}.items():
            self.assertEqual(d.minutes(text), want, text)

    def test_gpu(self):
        for o, want in (({"gpus": "a100:1"}, "A100"), ({"gres": "gpu:l4:1"}, "L4"),
                        ({"gres": "gres/gpu:l4"}, "L4"), ({"gpus": "t4"}, "T4"),
                        ({"gpus": "1"}, None), ({}, None)):
            self.assertEqual(d.sbatch_gpu(o), want, o)
        with self.assertRaises(d.BadRequest):
            d.sbatch_gpu({"gpus": "a100:4"})

    def test_array_and_expand(self):
        for text, n in {"1-3%1": 3, "0-10:5": 3, "1,4,9": 3, None: 1}.items():
            self.assertEqual(d.array_size(text), n)
        env = {"SLURM_JOB_ID": "7", "SLURM_JOB_NAME": "t"}
        self.assertEqual(d.expand("r/%x-%j-%%", env), "r/t-7-%")


class Cost(unittest.TestCase):
    def test_worst_case_uses_dearest_gpu_and_all_tasks(self):
        units, unknown = cost.estimate(["L4", "A100"], 225, tasks=2)
        self.assertAlmostEqual(units, 7.52 * 4 * 2)
        self.assertEqual(unknown, [])
        self.assertEqual(cost.estimate(["H100"], 60)[1], ["H100"])

    def test_measured_rate_wins(self):
        with mock.patch.object(config, "read_json", return_value={"T4": 2.0}):
            self.assertEqual(cost.rate("T4"), 2.0)

    def test_no_terminal_means_no(self):
        opts = json.dumps({"gpus": "t4:1", "time": "10"})
        env = {**os.environ, "COLABQ_COLAB": "false", "PYTHONPATH": str(SRC)}
        run = lambda **e: subprocess.run(
            [sys.executable, "-m", "colabq.cost", opts], env={**env, **e},
            capture_output=True, text=True, start_new_session=True)
        self.assertEqual((run().returncode, run().stdout), (1, ""))
        self.assertEqual(run(COLAB_APPROVE="1").stdout, "colab-ok:T4:10:0:0:1\n")

    def test_slurm_checks_the_script(self):
        folder = tempfile.mkdtemp(dir=TMP)
        Path(folder, "job.sh").write_text("#COLAB --gpu T4 --pip r.txt\n")
        opts = {"chdir": folder, "argv": ["job.sh"], "time": "10"}
        env = {**os.environ, "COLABQ_COLAB": "false", "PYTHONPATH": str(SRC), "COLAB_APPROVE": "1"}
        run = lambda: subprocess.run([sys.executable, "-m", "colabq.cost", json.dumps(opts)],
                                     env=env, capture_output=True, text=True)
        self.assertIn("there is no r.txt", run().stderr)
        Path(folder, "r.txt").write_text("")
        self.assertEqual(run().stdout, "colab-ok:T4:10:0:0:1\n")


class Classify(unittest.TestCase):
    EXTRA = ({}, {"FORCE_COLOR": "1", "COLUMNS": "80"})

    def test_real_cli_errors(self):
        """Drive the installed CLI against canned HTTP answers."""
        if not importlib.util.find_spec("colab_cli"):
            self.skipTest("colab CLI not installed")
        code = (
            "import sys, requests\n"
            "from colab_cli import common, cli, client\n"
            "status = int(sys.argv.pop(1))\n"
            "class S:\n"
            "  def request(self, method, url, headers=None, params=None, **k):\n"
            "    if status == 0 and method == 'POST': raise requests.exceptions.ReadTimeout('x')\n"
            "    r = requests.Response(); r.request = requests.Request(method, url).prepare()\n"
            "    if method == 'GET':\n"
            "      r.status_code = 200; r._content = b'{\"acc\":\"T4\",\"nbh\":\"a\",\"token\":\"t\",\"variant\":\"GPU\"}'\n"
            "    else:\n"
            "      r.status_code = status; r._content = b'no'\n"
            "      r.reason = {503:'Service Unavailable',429:'Too Many Requests',412:'Precondition Failed',"
            "400:'Bad Request',401:'Unauthorized',502:'Bad Gateway'}[status]\n"
            "    return r\n"
            "common.State.client = property(lambda self: client.Client(client.Prod(), S()))\n"
            "cli.main()\n")
        want = {503: colab.Answer.FULL, 429: colab.Answer.LIMIT, 412: colab.Answer.LIMIT,
                400: colab.Answer.NOT_ENTITLED, 401: colab.Answer.SIGN_IN, 502: colab.Answer.UNKNOWN,
                0: colab.Answer.UNKNOWN}
        procs = {(s, len(extra)): subprocess.Popen(
            [sys.executable, "-c", code, str(s), "--config", f"{TMP}/s{s}.json", "new", "-s", "x", "--gpu", "T4"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env=colab.environ() | extra) for s in want for extra in self.EXTRA}
        for (s, _), p in procs.items():
            out = p.communicate(timeout=50)[0]
            self.assertEqual(colab.classify(p.returncode, out), want[s], f"{s}: {out[-600:]}")

    def test_messages_are_not_wrapped(self):
        code = "from rich.console import Console; Console().print('x ' * 150)"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=colab.environ() | {"FORCE_COLOR": "1"}).stdout
        self.assertEqual(len(out.splitlines()), 1)


class Watch(unittest.TestCase):
    """Each answer Colab can give, with Slurm stubbed out."""

    def setUp(self):
        self.ran = []
        self.w = watcher.Watcher()
        self.w.status = {"balance": 100, "balance_at": time.time()}
        self.answers = {}
        self.sessions = [{}, {}]
        self.asked = []
        def new(name, gpu, hm):
            self.asked.append((name, gpu))
            return self.answers[gpu], ""
        for target, name, value in (
            (colab, "new", new),
            (colab, "sessions", lambda: self.sessions.pop(0)),
            (watcher, "backend", slurm),
            (slurm, "run", lambda *a: self.ran.append(a) or subprocess.CompletedProcess(a, 0, "", "")),
            (slurm, "show", lambda i: {"JobId": i, "JobState": "PENDING"}),
        ):
            p = mock.patch.object(target, name, value); p.start(); self.addCleanup(p.stop)

    def job(self, i, gpus, minutes=60):
        return {"id": str(i), "gpus": gpus, "minutes": minutes, "high_mem": False, "stdout": None,
                "retries": 0}

    def text(self):
        return " | ".join(" ".join(a) for a in self.ran)

    def test_full_tries_each_type_once_in_order(self):
        self.answers = {"A100": colab.Answer.FULL, "L4": colab.Answer.FULL}
        self.w.round([self.job(1, ["A100", "L4"]), self.job(2, ["L4"])], 1)
        self.assertEqual(self.asked, [("colabq-1", "A100"), ("colabq-1", "L4")])
        self.assertIn("A100/L4 full", self.text())
        self.assertEqual(self.w.backoff, 0)

    def test_fallback_goes_to_oldest(self):
        self.answers = {"A100": colab.Answer.FULL, "L4": colab.Answer.GRANTED}
        self.w.round([self.job(1, ["A100", "L4"]), self.job(2, ["L4"])], 1)
        self.assertEqual(len(self.asked), 2)
        self.assertIn("scontrol release 1", self.text())
        self.assertNotIn("release 2", self.text())

    def test_limit_backs_off_to_30_minutes(self):
        self.answers = {"T4": colab.Answer.LIMIT}
        seen = []
        for _ in range(5):
            self.sessions = [{}]
            self.w.round([self.job(1, ["T4"]), self.job(2, ["T4"])], 1)
            seen.append(self.w.backoff)
        self.assertEqual(seen, [300, 600, 1200, 1800, 1800])
        self.assertEqual(len(self.asked), 5)

    def test_not_entitled(self):
        self.answers = {"H100": colab.Answer.NOT_ENTITLED, "T4": colab.Answer.FULL}
        self.w.round([self.job(1, ["H100", "T4"]), self.job(2, ["H100"])], 1)
        self.assertIn("AdminComment=colab gpus=T4 min=60 hm=0 retries=0", self.text())
        self.assertIn("scancel 2", self.text())
        self.assertNotIn("scancel 1", self.text())

    def test_sign_in_pauses_until_it_works(self):
        self.answers = {"T4": colab.Answer.SIGN_IN}
        self.w.round([self.job(1, ["T4"])], 1)
        with mock.patch.object(colab, "usage", return_value=None):
            self.assertTrue(self.w.paused())
        with mock.patch.object(colab, "usage", return_value={"balance": 1}):
            self.assertFalse(self.w.paused())

    def test_unknown_pauses_only_if_a_machine_appeared(self):
        self.answers = {"T4": colab.Answer.UNKNOWN}
        self.sessions = [{"mine": "?"}, {"mine": "?"}]
        self.w.round([self.job(1, ["T4"])], 1)
        self.assertFalse(self.w.status.get("paused"))
        self.sessions = [{"mine": "?"}, {"mine": "?", "new": "?"}, {"new": "?"}, {"mine": "?"}]
        self.w.round([self.job(1, ["T4"])], 1)
        self.assertTrue(self.w.paused())
        self.assertFalse(self.w.paused())

    def test_no_known_positive_balance_no_machine(self):
        """Colab allows SSH only with a positive balance."""
        self.answers = {"T4": colab.Answer.GRANTED}
        self.w.status = {"balance": 100, "balance_at": time.time() - 3600}
        for found, text in ((None, "Could not read"), ({"balance": 0.0}, "balance is 0")):
            with mock.patch.object(colab, "usage", return_value=found):
                self.w.round([self.job(1, ["T4"])], 1)
            self.assertEqual(self.asked, [])
            self.assertIn(text, self.w.status["message"])
            self.w.status = {}

    def test_interval_cannot_go_below_two_minutes(self):
        env = {k: v for k, v in os.environ.items() if k != "COLABQ_COLAB"}
        out = subprocess.run(
            [sys.executable, "-c", "from colabq import watcher; print(watcher.INTERVAL)"],
            env={**env, "COLABQ_INTERVAL": "5", "PYTHONPATH": str(SRC)},
            capture_output=True, text=True).stdout
        self.assertEqual(out, "120\n")

    def test_too_little_balance_is_never_asked(self):
        self.answers = {"A100": colab.Answer.GRANTED}
        self.w.round([self.job(1, ["A100"], 1440)], 1)
        self.assertEqual(self.asked, [])
        self.assertIn("balance 100.0", self.text())


class Sync(unittest.TestCase):
    def setUp(self):
        t = Path(tempfile.mkdtemp(dir=TMP))
        self.local, self.box = t / "local", t / "box"
        self.remote = self.box / "job"
        for p in (self.local / "src", self.local / ".git", self.local / "data", self.remote):
            p.mkdir(parents=True)
        (self.local / "src/a.py").write_text("a")
        (self.local / "keep.txt").write_text("mine")
        (self.local / ".git/x").write_text("x")
        (self.local / ".env").write_text("API_KEY=1")
        (self.local / "src/server.pem").write_text("key")
        (self.local / "data/d").write_text("d")
        (self.local / ".colabignore").write_text("# big\ndata/\n")
        self.said = []
        self.runner = self.box / "vm_runner.py"
        self.runner.write_bytes((SRC / "colabq/vm_runner.py").read_bytes())
        f = io.BytesIO()
        self.known = sync.push(self.local, f, self.said.append)
        f.seek(0)
        tarfile.open(fileobj=f).extractall(self.remote, filter="data")
        (self.box / "job.json").write_text(json.dumps({
            "workdir": str(self.remote), "ignore": sync.patterns(self.local), "max_file": 1000}))
        self.vm("baseline")
        self.ack = ""

    def vm(self, *a, **k):
        return subprocess.run([sys.executable, self.runner, *a], check=True, **k)

    def pull(self, apply=True):
        p = self.box / "out.tgz"
        with open(p, "wb") as f:
            self.vm("pack", *(self.ack or "-").split(), stdout=f)
        with tarfile.open(p) as t:
            names = t.getnames()[1:]
        if apply:
            self.ack = sync.pull(p, self.local, self.known, 9, self.said.append)
        return names

    def test_round_trip(self):
        sent = sorted(str(p.relative_to(self.remote)) for p in self.remote.rglob("*") if p.is_file())
        self.assertEqual(sent, [".colabignore", "keep.txt", "src/a.py"])
        self.assertEqual(sum("may hold secrets" in x for x in self.said), 2)
        self.assertEqual(self.pull(), [])
        (self.remote / "out").mkdir()
        (self.remote / "out/r.txt").write_text("result")
        (self.remote / "big").write_bytes(b"x" * 2000)
        (self.remote / "keep.txt").write_text("job")
        self.assertEqual(self.pull(apply=False), ["files/keep.txt", "files/out/r.txt"])
        self.assertEqual(self.pull(), ["files/keep.txt", "files/out/r.txt"])
        self.assertEqual((self.local / "out/r.txt").read_text(), "result")
        self.assertEqual((self.local / "keep.txt").read_text(), "job")
        self.assertTrue(any("over 0 MB: big" in x for x in self.said))
        self.assertEqual(self.pull(), [])

    def test_large_files_come_back_at_the_end(self):
        job = json.loads((self.box / "job.json").read_text())
        (self.box / "job.json").write_text(json.dumps({**job, "large": 100}))
        (self.remote / "w.pt").write_bytes(b"w" * 500)
        (self.remote / "w.pt").chmod(0o640)
        (self.remote / "huge").write_bytes(b"x" * 2000)
        (self.remote / "small").write_text("s")
        self.assertEqual(self.pull(), ["files/small"])
        self.assertEqual(self.pull(), [])
        self.ack += " large"
        self.assertEqual(self.pull(), ["files/w.pt"])
        self.assertEqual((self.local / "w.pt").read_bytes(), b"w" * 500)
        self.assertEqual((self.local / "w.pt").stat().st_mode & 0o777, 0o640)
        self.assertFalse((self.local / "huge").exists())
        self.assertEqual(sum("huge" in x for x in self.said), 1)
        self.ack += " large"
        self.assertEqual(self.pull(), [])

    def test_no_part_is_left_behind(self):
        (self.remote / "r").write_text("x")
        with mock.patch.object(sync.shutil, "copyfileobj", side_effect=OSError(28, "full")), \
                self.assertRaises(OSError):
            self.pull()
        self.assertEqual([p for p in self.local.iterdir() if ".part" in p.name], [])

    def test_conflict_keeps_both(self):
        (self.local / "keep.txt").write_text("edited here")
        (self.remote / "keep.txt").write_text("job")
        self.pull()
        self.assertEqual((self.local / "keep.txt").read_text(), "edited here")
        self.assertEqual((self.local / "keep.txt.job9").read_text(), "job")

    def test_unsafe_paths(self):
        outside = Path(tempfile.mkdtemp(dir=TMP))
        (self.local / "link").symlink_to(outside)
        p = self.box / "evil.tgz"
        with tarfile.open(p, "w:gz") as t:
            for name, data in (("./meta", b'{"id":"1","too_big":[]}'), ("files/../../x", b"x"),
                               ("files//etc/x", b"x"), ("files/link/x", b"x")):
                i = tarfile.TarInfo(name); i.size = len(data); t.addfile(i, io.BytesIO(data))
        sync.pull(p, self.local, self.known, 9, self.said.append)
        self.assertEqual(list(outside.iterdir()), [])
        self.assertEqual(sum("unsafe" in x for x in self.said), 3)

    def test_ignored_files_do_not_come_back(self):
        p = self.box / "hooks.tgz"
        with tarfile.open(p, "w:gz") as t:
            for name, data in (("./meta", b'{"id":"1","too_big":[]}'),
                               ("files/.git/hooks/pre-commit", b"x"), ("files/.env", b"x")):
                i = tarfile.TarInfo(name)
                i.size = len(data)
                t.addfile(i, io.BytesIO(data))
        sync.pull(p, self.local, self.known, 9, self.said.append)
        self.assertFalse((self.local / ".git/hooks").exists())
        self.assertEqual((self.local / ".env").read_text(), "API_KEY=1")

    def test_secret_file_can_be_allowed(self):
        (self.local / ".colabignore").write_text("!.env\n")
        self.assertNotIn(".env", sync.patterns(self.local))
        self.assertIn("*.pem", sync.patterns(self.local))

    def test_large_and_unreadable_files_stay(self):
        (self.local / "locked").write_text("x")
        (self.local / "locked").chmod(0)
        with mock.patch.object(sync, "MAX_FILE", 3):
            sent = sync.push(self.local, io.BytesIO(), self.said.append)
        self.assertNotIn("keep.txt", sent)
        self.assertIn("Not copied, over 100 MB: keep.txt", self.said)
        if os.getuid():
            self.assertNotIn("locked", sent)

    def test_a_broken_pack_is_refused(self):
        p = self.box / "bad.tgz"
        with tarfile.open(p, "w:gz") as t:
            t.addfile(tarfile.TarInfo("other"))
        with self.assertRaises(sync.SyncError):
            sync.pull(p, self.local, self.known, 9, self.said.append)

    def test_too_much(self):
        with mock.patch.object(sync, "MAX_TOTAL", 2), self.assertRaises(sync.SyncError):
            sync.push(self.local, io.BytesIO(), self.said.append)


class Misc(unittest.TestCase):
    def test_only_named_variables_are_sent(self):
        e = launcher.remote_env(
            {"HOME": "/h", "LR": "3", "OPENAI_API_KEY": "secret", "SLURM_JOB_ID": "4",
             "SLURM_CONF": "/etc"}, "/w", ["LR"])
        self.assertEqual(e, {"LR": "3", "SLURM_JOB_ID": "4", "SLURM_SUBMIT_DIR": "/w",
                             "SLURM_JOB_GPUS": "0", "SLURM_GPUS_ON_NODE": "1"})

    def test_srun(self):
        run = lambda *a: subprocess.run(
            [sys.executable, SRC / "colabq/srun", *a], capture_output=True, text=True)
        self.assertEqual(run("-n", "1", "--gpus=1", "-u", "echo", "-n", "hi").stdout, "hi")
        self.assertEqual(run("--ntasks=4", "echo").returncode, 1)
        self.assertEqual(run("--mpi", "none", "--", "echo", "hi").stdout, "hi\n")
        self.assertIn("no command", run("-n1").stderr)
        self.assertIn("no-such-program", run("no-such-program").stderr)

    def test_secret_mode(self):
        config.write_secret(config.SSH_KEY, "t")
        self.assertEqual(config.SSH_KEY.stat().st_mode & 0o777, 0o600)

    def test_scontrol_fields(self):
        f = slurm.fields("JobId=3 ArrayTaskId=1 Priority=0 Comment=a b c StdOut=/x/y z AdminComment=colab gpus=A min=1 hm=0 End=")
        self.assertEqual((f["JobId"], f["Comment"], f["StdOut"]), ("3", "a b c", "/x/y z"))


class Login(unittest.TestCase):
    def test_failed_sign_in_keeps_the_old_settings(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "settings.json"
            f.write_text('{"auth": "adc", "interval": 300}')
            a = mock.Mock(hf_only=False, file_keyring=True, adc=False)
            with mock.patch.object(config, "SETTINGS", f), \
                    mock.patch.object(cli.importlib.util, "find_spec", return_value=True), \
                    mock.patch.object(cli.subprocess, "run"), \
                    mock.patch.object(cli.colab, "usage", return_value=None), \
                    mock.patch.object(sys, "stderr", io.StringIO()):
                self.assertEqual(cli.login(a), 1)
            self.assertEqual(json.loads(f.read_text()), {"auth": "adc", "interval": 300})


class Release(unittest.TestCase):
    def test_machine_is_given_back_when_nobody_collects(self):
        asked = []

        class Colab(BaseHTTPRequestHandler):
            def do_POST(self):
                asked.append((time.time(), self.path))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass

        server = HTTPServer(("127.0.0.1", 0), Colab)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        box = Path(tempfile.mkdtemp(dir=TMP)) / "_colabq"
        box.mkdir()
        runner = box / "vm_runner.py"
        runner.write_bytes((SRC / "colabq/vm_runner.py").read_bytes())
        (box / "job.json").write_text('{"release_after": 6}')
        (box / "exit.json").write_text('{"code": 0}')
        start = time.time()
        p = subprocess.Popen(
            [sys.executable, runner, "release"], stdout=subprocess.DEVNULL,
            env={**os.environ, "TBE_RUNTIME_ADDR": f"127.0.0.1:{server.server_port}"})
        time.sleep(1)
        subprocess.run([sys.executable, runner, "result"], check=True, stdout=subprocess.DEVNULL)
        self.assertEqual(p.wait(timeout=30), 0)
        self.assertEqual([x[1] for x in asked], ["/unassign"])
        self.assertGreater(asked[0][0] - start, 6.9)


class Local(unittest.TestCase):
    def test_options(self):
        o, rest, ignored = local.parse(
            ["-J", "x", "-t5", "--gpus=t4:1", "-A", "lab", "--mem=4G", "-y", "job.sh", "-x"], "t")
        self.assertEqual(o, {"job-name": "x", "time": "5", "gpus": "t4:1", "yes": True})
        self.assertEqual((rest, ignored), (["job.sh", "-x"], ["--account", "--mem"]))
        for bad in (["--begin=now"], ["--export=ALL"], ["--time"]):
            with self.assertRaises(d.BadRequest):
                local.parse(bad, "t")

    def test_script_options_stop_at_the_first_command(self):
        o, _ = local.script_options("#!/bin/sh\n#SBATCH -t 5 # note\n\nls\n#SBATCH -t 9\n")
        self.assertEqual(o, {"time": "5"})

    def test_home_and_root_are_refused(self):
        for folder in (Path("/"), Path.home(), Path.home().parent):
            with self.assertRaises(d.BadRequest):
                local.check_folder(folder.resolve())
        local.check_folder(Path.home().resolve() / "project")

    def test_blocked(self):
        def job(i, state, **k):
            return {"id": i, "state": state, "name": "n" + i[0], "array_job": None, "array_limit": None,
                    "depends": [], **k}
        groups = local.grouped((
            job("1", "COMPLETED"), job("2", "FAILED"), job("3", "RUNNING"),
            job("4_0", "COMPLETED", array_job="4"), job("4_1", "PENDING", array_job="4")))
        for kind, on, want in (
            ("afterok", "1", None), ("afterok", "2", "never"), ("afterany", "2", None),
            ("afternotok", "2", None), ("afternotok", "1", "never"),
            ("afterok", "3", "waiting for job 3"), ("afterany", "4", "waiting for job 4"),
        ):
            got = local.blocked(job("9", "PENDING", depends=[[kind, [on]]]), groups, {})
            self.assertEqual(got, want, (kind, on))

    def test_singleton_waits_for_earlier_jobs_of_the_same_name(self):
        def job(i, state, name="train"):
            return {"id": i, "state": state, "name": name, "array_job": None, "array_limit": None,
                    "depends": [["singleton", []]]}
        found = [job("2", "COMPLETED"), job("9", "RUNNING"), job("10", "PENDING"), job("11", "PENDING", "x")]
        got = [local.blocked(j, local.grouped(found), {}) for j in found]
        self.assertEqual(got, [None, None, "waiting for job 9 of the same name", None])
        self.assertEqual(local.dependencies("singleton"), [["singleton", []]])

