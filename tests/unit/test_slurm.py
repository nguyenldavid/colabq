import subprocess
import time
from unittest import mock

from helpers import Case

from colabq import backends, config
from colabq.backends import local, slurm


def done(code=0, out="", err=""):
    return subprocess.CompletedProcess([], code, out, err)


class Slurm(Case):
    def setUp(self):
        self.run_ = self.patch(slurm, "run", mock.Mock(return_value=done()))

    def test_backend_choice(self):
        for name, module in (("local", local), ("slurm", slurm)):
            self.patch(config, "BACKEND", name)
            self.assertIs(backends.current(), module)

    def test_show_and_state(self):
        for answer, shown, state in (
            (done(0, "JobId=3 JobState=RUNNING StdOut=/a b\n"), "3", "RUNNING"),
            (done(1, "", "slurm_load_jobs error: Invalid job id specified"), None, "GONE"),
            (done(1, "", "Unable to contact slurm controller"), None, None),
            (done(0, ""), None, "GONE"),
        ):
            self.run_.return_value = answer
            self.assertEqual((slurm.show(3) or {}).get("JobId"), shown)
            self.assertEqual(slurm.state(3), state)

    def test_about_and_cancelled(self):
        self.run_.return_value = done(0, "JobId=3 JobState=CANCELLED by 1000 StdOut=/a b\n")
        self.assertEqual(slurm.about(3), {"id": "3", "stdout": "/a b"})
        self.assertTrue(slurm.cancelled(3))

    def test_held_jobs(self):
        later = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + 900))
        ours = {"AdminComment": "colab gpus=A100,L4 min=60 hm=1", "Priority": "0",
                "EligibleTime": "2020-01-01T00:00:00"}
        shown = {
            "1": ours, "2": {}, "3": {**ours, "AdminComment": ""}, "4": {**ours, "Priority": "9"},
            "5": {**ours, "Dependency": "afterok:1(unfulfilled)"}, "6": {**ours, "EligibleTime": later},
            "7": {**ours, "EligibleTime": "Unknown",
                  "AdminComment": "colab gpus=T4 min=5 hm=0 retries=2"},
        }
        self.run_.return_value = done(0, "\n".join(shown))
        self.patch(slurm, "show", shown.get)
        found = slurm.held_jobs()
        self.assertEqual([j["id"] for j in found], ["1", "7"])
        self.assertEqual(found[0], {"id": "1", "gpus": ["A100", "L4"], "minutes": 60, "high_mem": True,
                                    "retries": 0})
        self.assertEqual(found[1]["retries"], 2)
        self.run_.return_value = done(1)
        self.assertEqual(slurm.held_jobs(), [])

    def test_changes(self):
        slurm.set_gpus({"id": "4", "gpus": ["T4"], "minutes": 5, "high_mem": False, "retries": 1})
        self.assertIn("AdminComment=colab gpus=T4 min=5 hm=0 retries=1", self.run_.call_args.args)
        slurm.hold("4")
        self.assertEqual(self.run_.call_args.args, ("scontrol", "hold", "4"))
        slurm.cancel("4")
        self.assertEqual(self.run_.call_args.args, ("scancel", "4"))
        self.assertIsNone(slurm.release("4"))
        self.run_.return_value = done(1, "", "no such job\n")
        self.assertEqual(slurm.release("4"), "no such job")

    def test_requeue(self):
        self.run_.return_value = done(0, "JobId=4 JobState=RUNNING\n")
        self.assertTrue(slurm.requeue("4", "again"))
        self.assertEqual([c.args for c in self.run_.call_args_list[-2:]], [
            ("scontrol", "update", "JobId=4", "Requeue=1", "Comment=again"),
            ("scontrol", "requeuehold", "Incomplete", "4")])
        self.run_.return_value = done(0, "JobId=4 JobState=CANCELLED\n")
        self.run_.reset_mock()
        self.assertFalse(slurm.requeue("4", "again"))
        self.run_.assert_called_once()

    def test_describe(self):
        self.run_.return_value = done(
            0, "JobId=4 JobName=a b JobState=RUNNING Comment=on it WorkDir=/w StdOut=/o\n")
        self.assertEqual(slurm.describe("4"), [{
            "id": "4", "name": "a b", "state": "RUNNING", "note": "on it", "folder": "/w", "stdout": "/o"}])
        self.run_.return_value = done(1, "", "Invalid job id specified")
        self.assertEqual(slurm.describe("4"), [])

    def test_split_returns_the_new_id(self):
        self.run_.return_value = done(0, "JobId=12 JobState=PENDING\n")
        self.assertEqual(slurm.split("9_2"), "12")
        self.run_.return_value = done(0, "")
        self.assertEqual(slurm.split("9"), "9")


class Run(Case):
    def test_run_captures_text(self):
        self.assertEqual(slurm.run("echo", "hi").stdout, "hi\n")
