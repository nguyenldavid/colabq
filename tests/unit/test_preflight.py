import shutil
import subprocess
import time
import types
import unittest
import zipfile
from unittest import mock

from helpers import Case

from colabq import config, hub, notify, preflight
from colabq.directives import BadRequest


class Syntax(Case):
    def bash(self, version):
        real = subprocess.run

        def run(argv, **kw):
            if "-c" in argv:
                return subprocess.CompletedProcess(argv, 0, version)
            return real(argv, **kw)

        self.patch(preflight, "subprocess", types.SimpleNamespace(
            run=run, TimeoutExpired=subprocess.TimeoutExpired))

    def test_good_or_not_shell(self):
        for text in ("", "echo hi\n", "#!/bin/bash\nif true; then echo; fi\n",
                     "#!/usr/bin/env python3\nif True:\n  pass\n"):
            self.assertIsNone(preflight.syntax(text))

    def test_errors(self):
        bad = "#!/bin/bash\nif true; then\necho\n"
        self.bash("5\n")
        with self.assertRaisesRegex(BadRequest, "syntax error in the script: line"):
            preflight.syntax(bad)
        self.bash("3\n")
        self.assertRegex(preflight.syntax(bad), "Perhaps a syntax error.*bash 3")

    def test_without_bash(self):
        self.patch(preflight.subprocess, "run", mock.Mock(side_effect=FileNotFoundError))
        self.assertIsNone(preflight.syntax("if"))


class Packages(Case):
    def setUp(self):
        self.dir = self.folder()
        self.patch(config, "STATE", self.folder())

    def check(self, *names):
        return preflight.packages({"pip": list(names), "gpus": ["L4"]}, self.dir)

    def wheel(self, name, version, *needs, python=">=3.8"):
        with zipfile.ZipFile(self.dir / f"{name}-{version}-py3-none-any.whl", "w") as z:
            info = f"{name}-{version}.dist-info/"
            z.writestr(info + "METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
                       f"Requires-Python: {python}\n" + "".join(f"Requires-Dist: {n}\n" for n in needs))
            z.writestr(info + "WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
            z.writestr(info + "RECORD", "")

    def ask(self, *lines):
        (self.dir / "r.txt").write_text("\n".join(("--no-index", "--find-links .", *lines)))
        return self.check("r.txt")

    @unittest.skipUnless(shutil.which("uv"), "needs uv")
    def test_with_uv(self):
        self.wheel("aaa", "1.0", "bbb>=2")
        self.wheel("bbb", "1.0")
        self.wheel("bbb", "2.0")
        self.wheel("new", "1.0", python=">=3.14")
        self.assertIsNone(self.ask("aaa"))
        with self.assertRaisesRegex(BadRequest, "--pip r.txt: No solution found.*: Because.*aaa.* on bbb>=2.*bbb==1.0"):
            self.ask("aaa==1.0", "bbb==1.0")
        with self.assertRaisesRegex(BadRequest, "Couldn't parse"):
            self.ask("aaa===")
        self.assertRegex(self.ask("aaa==1.0+cu130"), "Could not check the versions in r.txt")
        self.assertRegex(self.ask("new"), "Could not check.*Python")
        config.write_json(config.STATE / "base-env/L4.json", {"python": "3.14.2"})
        self.assertIsNone(self.ask("new"))
        config.write_json(config.STATE / "base-env/L4.json", {"python": "3.13.18"})
        with self.assertRaisesRegex(BadRequest, "Python"):
            self.ask("new")

    def test_files(self):
        self.assertIsNone(self.check())
        with self.assertRaisesRegex(BadRequest, "there is no r.txt"):
            self.check("r.txt")
        (self.dir / "r.txt").touch()
        (self.dir / ".colabignore").write_text("*.txt\n")
        with self.assertRaisesRegex(BadRequest, "not copied to Colab"):
            self.check("r.txt")

    def test_without_an_answer(self):
        (self.dir / "r.txt").touch()
        self.patch(preflight.shutil, "which", lambda *a, **kw: None)
        self.assertRegex(self.check("r.txt"), "that needs uv")
        self.patch(preflight.shutil, "which", lambda *a, **kw: "uv")
        self.patch(preflight.subprocess, "run", mock.Mock(side_effect=subprocess.TimeoutExpired("uv", 1)))
        self.assertRegex(self.check("r.txt"), "no answer from uv")


class Addresses(Case):
    def check(self, answers, *data, save=(), token="tok"):
        self.patch(hub, "token", lambda: token)
        self.asked = []

        def ask(path, token, body=None):
            self.asked.append(path)
            return answers.pop(0)

        self.patch(preflight, "ask", ask)
        return preflight.addresses({"data": [[x, "/d"] for x in data], "save": [["/s", x] for x in save]})

    def test_split(self):
        for url, want in (
            ("hf://datasets/me/d@v1/a/b", ("dataset", "me/d", "v1", "a/b")),
            ("hf://models/me/m", ("model", "me/m", "", "")), ("hf://me/m", ("model", "me/m", "", "")),
            ("hf://buckets/me/b/%x-%j", ("bucket", "me/b", "", "%x-%j")),
        ):
            self.assertEqual(preflight.split(url), want)

    def test_good(self):
        self.assertEqual(self.check([]), [])
        self.assertEqual(self.check([(200, None), (200, [{}]), (200, None)], "hf://datasets/me/d/sub",
                                    save=["hf://buckets/me/b/%j"]), [])
        self.assertEqual(self.asked, ["datasets/me/d/auth-check", "datasets/me/d/paths-info/main",
                                      "buckets/me/b"])

    def test_bad(self):
        for answers, url, text in (
            ([(401, None)], "hf://me/m", "no access$"), ([(404, None)], "hf://buckets/me/b", "does not exist"),
            ([(200, None), (404, None)], "hf://me/m@v9", "no revision 'v9'"),
            ([(200, None), (200, [])], "hf://me/m/x", "has no 'x'"),
        ):
            with self.assertRaisesRegex(BadRequest, text):
                self.check(answers, url)
        with self.assertRaisesRegex(BadRequest, "colabq login --hf-only"):
            self.check([(401, None)], "hf://me/m", token=None)

    def test_no_answer_is_only_a_warning(self):
        for status in (0, 429, 500):
            self.assertEqual(len(self.check([(status, None)], "hf://me/m")), 1)
        self.assertEqual(preflight.ask.__name__, "ask")

    def test_ask(self):
        self.assertEqual(preflight.ask("models/me/m", "tok"), (0, None))
        reply = mock.MagicMock(status=200)
        reply.__enter__.return_value = reply
        reply.read.return_value = b"[1]"
        sent = self.patch(preflight.urllib.request, "urlopen", mock.Mock(return_value=reply))
        self.assertEqual(preflight.ask("x", "tok", {"paths": ["a"]}), (200, [1]))
        self.assertEqual(sent.call_args.args[0].get_header("Authorization"), "Bearer tok")
        self.assertEqual(preflight.ask("x", None), (200, None))
        self.assertIsNone(sent.call_args.args[0].get_header("Authorization"))
        sent.side_effect = preflight.urllib.error.HTTPError("u", 401, "no", {}, None)
        self.assertEqual(preflight.ask("x", None), (401, None))


class Notify(Case):
    def test_command(self):
        base = self.folder()
        self.patch(config, "STATE", base)
        self.patch(config, "SETTINGS", base / "settings.json")
        notify.send("1", "a", "RUNNING")
        out = base / "out"
        config.write_json(config.SETTINGS, {
            "notify_cmd": f'echo "$COLABQ_JOB_ID $COLABQ_JOB_NAME $COLABQ_JOB_STATE $COLABQ_JOB_NOTE" > {out}.t'
            f" && mv {out}.t {out}"})
        notify.send("1", "a; b", "FAILED", "exit code 3")
        for _ in range(50):
            if out.exists():
                break
            time.sleep(0.1)
        self.assertEqual(out.read_text(), "1 a; b FAILED exit code 3\n")

    def test_never_stops_a_job(self):
        self.patch(config, "SETTINGS", self.folder() / "settings.json")
        config.write_json(config.SETTINGS, {"notify_cmd": "true"})
        self.patch(notify.subprocess, "Popen", mock.Mock(side_effect=OSError))
        notify.send("1", None, "FAILED")
