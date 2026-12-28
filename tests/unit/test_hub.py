import os
from unittest import mock

from helpers import Case, captured

from colabq import config, hub

FAKE = """#!/bin/sh
case "$2" in
  token) [ -e "$0.in" ] && echo "tok${HF_TOKEN}" ;;
  login) [ -e "$0.refuse" ] || touch "$0.in" ;;
esac
"""


class Hub(Case):
    def setUp(self):
        self.base = self.folder()
        self.patch(config, "SETTINGS", self.base / "settings.json")
        self.patch(config, "HOME", self.base)
        self.env(PATH="/usr/bin:/bin", HF_TOKEN="other")
        self.hf = self.base / ".local/bin/hf"

    def install(self):
        self.hf.parent.mkdir(parents=True)
        self.hf.write_text(FAKE)
        self.hf.chmod(0o755)

    def test_not_installed(self):
        with captured() as (out, _):
            self.assertFalse(hub.login())
        self.assertIn(hub.INSTALL, out.text())
        self.assertIsNone(hub.current())

    def test_sign_in(self):
        self.install()
        (self.base / ".local/bin/hf.refuse").touch()
        self.assertFalse(hub.login())
        self.assertFalse(config.SETTINGS.exists())
        os.unlink(self.base / ".local/bin/hf.refuse")
        config.write_json(config.SETTINGS, {"auth": "adc"})
        self.assertTrue(hub.login())
        self.assertEqual(config.read_json(config.SETTINGS), {"auth": "adc", "hf": True})
        self.assertEqual(hub.token(), "tok")

    def test_other_sign_in_is_not_sent(self):
        self.install()
        (self.base / ".local/bin/hf.in").touch()
        self.assertEqual(hub.current(), "tok")
        self.assertIsNone(hub.token())

    def test_broken_command(self):
        self.install()
        self.patch(hub.subprocess, "run", mock.Mock(side_effect=OSError))
        self.assertIsNone(hub.current())
