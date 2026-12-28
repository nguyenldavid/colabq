import os
import subprocess
from pathlib import Path
from unittest import mock

from helpers import Case

from colabq import colab, config


class Calls(Case):
    def answer(self, code, out):
        return self.patch(colab, "call", mock.Mock(return_value=(code, out)))

    def test_new_builds_the_command(self):
        call = self.answer(0, "[colab] Session READY.")
        self.assertEqual(colab.new("s", "A100", True)[0], colab.Answer.GRANTED)
        self.assertEqual(call.call_args.args, ("new", "-s", "s", "--gpu", "A100", "--high-mem"))
        colab.new("s", "CPU")
        self.assertEqual(call.call_args.args, ("new", "-s", "s"))

    def test_sessions(self):
        self.answer(0, "[mine] m-1 | Hardware: T4\n[?] m-2 | Hardware: CPU\nnoise\n")
        self.assertEqual(colab.sessions(), {"m-1": "mine", "m-2": "?"})
        self.answer(1, "")
        self.assertIsNone(colab.sessions())

    def test_alive_and_stop(self):
        for code, out, alive in ((0, "[s] m-1 | T4", True), (1, "ConnectionError", None),
                                 (1, "[colab] Session 's' not found.", False)):
            self.answer(code, out)
            self.assertIs(colab.alive("s"), alive)
            self.assertIs(colab.stop("s"), alive is False)

    def test_usage(self):
        self.answer(0, "Current balance: 12.50 compute units\nUsage rate: 1.20/hr\nActive assignments: 2")
        self.assertEqual(colab.usage(), {"balance": 12.5, "rate": 1.2, "machines": 2})
        self.answer(0, "something else")
        self.assertIsNone(colab.usage())
        self.answer(1, "")
        self.assertIsNone(colab.usage())

    def test_real_process_and_timeout(self):
        fake = self.folder() / "colab"
        fake.write_text("#!/bin/sh\necho \"$2\"\n[ \"$2\" = slow ] && exec sleep 5\nexit 3\n")
        fake.chmod(0o755)
        self.patch(config, "FAKE_COLAB", str(fake))
        self.assertEqual(colab.call("hello"), (3, "hello\n"))
        self.assertIsNone(colab.call("slow", timeout=0.5)[0])


class Classify(Case):
    def test_answers_without_a_code(self):
        request = "ColabRequestError: Failed to issue request {} https://x: {}"
        for code, out, want in (
            (0, "[colab] Session READY.", colab.Answer.GRANTED),
            (1, "[colab] Backend returned HTTP 503 while allocating", colab.Answer.FULL),
            (1, "No valid default credentials found", colab.Answer.SIGN_IN),
            (1, request.format("POST", "Service Unavailable"), colab.Answer.FULL),
            (1, request.format("POST", "Too Many Requests"), colab.Answer.LIMIT),
            (1, request.format("POST", "Forbidden"), colab.Answer.SIGN_IN),
            (1, request.format("GET", "Bad Gateway"), colab.Answer.FULL),
            (1, request.format("POST", "Bad Gateway"), colab.Answer.UNKNOWN),
            (1, "google.auth.exceptions.RefreshError: gone", colab.Answer.SIGN_IN),
            (None, "", colab.Answer.UNKNOWN),
        ):
            self.assertEqual(colab.classify(code, out), want, out)


class SignIn(Case):
    def test_modes(self):
        self.patch(config, "FAKE_COLAB", None)
        for mode, flag, keyring in (("keyring", False, None), ("adc", True, None),
                                    ("file", False, "keyrings.alt.file.PlaintextKeyring")):
            self.patch(config, "read_json", mock.Mock(return_value={"auth": mode}))
            self.assertEqual("--auth=adc" in colab.base(), flag)
            with mock.patch.dict(os.environ):
                os.environ.pop("PYTHON_KEYRING_BACKEND", None)
                self.assertEqual(colab.environ().get("PYTHON_KEYRING_BACKEND"), keyring)


class Ssh(Case):
    def test_key_is_made_once_and_private(self):
        key = self.folder() / "secrets/ssh_key"
        self.patch(config, "SSH_KEY", key)
        self.patch(config, "SECRETS", key.parent)
        self.assertEqual(colab.ssh_key(), str(key))
        first = key.read_text()
        self.assertEqual(key.stat().st_mode & 0o777, 0o600)
        colab.ssh_key()
        self.assertEqual(key.read_text(), first)

    def test_ssh(self):
        self.patch(colab, "ssh_key", lambda: "/key")
        self.assertEqual(colab.ssh_argv("s", "ls")[-2:], ["--", "ls"])
        self.assertEqual(colab.ssh_argv("s")[-2:], ["-i", "/key"])
        run = self.patch(colab.subprocess, "run")
        run.return_value = subprocess.CompletedProcess([], 0)
        self.assertEqual(colab.ssh("s", "ls").returncode, 0)
        run.side_effect = subprocess.TimeoutExpired("ssh", 1)
        self.assertEqual(colab.ssh("s", "ls").returncode, colab.UNREACHABLE)


class Config(Case):
    def test_setting(self):
        f = Path(self.folder()) / "settings.json"
        self.patch(config, "SETTINGS", f)
        self.assertEqual(config.setting("interval", 180), 180.0)
        f.write_text('{"interval": 240, "max_machines": "many"}')
        self.assertEqual(config.setting("interval", 180), 240.0)
        self.assertEqual(config.setting("max_machines", 1), 1.0)
        self.env(COLABQ_INTERVAL="300")
        self.assertEqual(config.setting("interval", 180), 300.0)
