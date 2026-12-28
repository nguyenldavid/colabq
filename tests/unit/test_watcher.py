import fcntl
import os
import sys
import time
from unittest import mock

from helpers import Case, captured

from colabq import colab, config, watcher


class WatcherCase(Case):
    def setUp(self):
        base = self.folder()
        for name, path in (("STATE", base), ("JOBS", base / "jobs"), ("WATCHER", base / "watcher.json"),
                           ("RATES", base / "rates.json")):
            self.patch(config, name, path)
        self.logged = []
        self.patch(watcher, "log", self.logged.append)
        self.backend = self.patch(watcher, "backend")
        self.backend.cancelled.return_value = False
        self.backend.held_jobs.return_value = []
        self.w = watcher.Watcher()

    def state(self, **k):
        return {"job": "1", "slurm_id": "1", "stage": "running", "gpu": "T4", "high_mem": False,
                "granted": time.time() - 600, "stdout": str(config.STATE / "out"), **k}


class Tend(WatcherCase):
    def setUp(self):
        super().setUp()
        self.popen = self.patch(watcher.subprocess, "Popen")
        self.popen.return_value.poll.return_value = None

    def test_healthy_jobs_are_left_alone(self):
        for now in (None, "RUNNING", "COMPLETING", "CONFIGURING"):
            self.backend.state.return_value = now
            self.w.tend(self.state())
        self.backend.state.return_value = "PENDING"
        self.w.tend(self.state(granted=time.time()))
        self.popen.assert_not_called()

    def test_dead_job_is_recovered_once(self):
        self.backend.state.return_value = "DEAD"
        self.backend.cancelled.return_value = True
        self.w.tend(self.state())
        self.w.tend(self.state())
        self.popen.assert_called_once()
        self.assertEqual(self.popen.call_args.args[0][-3:], ["--recover", "1", "--cancel"])

    def test_job_that_never_started(self):
        self.backend.state.return_value = "PENDING"
        self.w.tend(self.state(stdout="/no/such/folder/out"))
        self.backend.hold.assert_called_once_with("1")
        self.popen.assert_called_once()


class Money(WatcherCase):
    def usage(self, found):
        return self.patch(colab, "usage", mock.Mock(return_value=found))

    def test_rate_is_learned_only_when_it_is_certain(self):
        one = {"balance": 9.0, "rate": 1.3, "machines": 1}
        for found, state in ((None, {}), ({**one, "machines": 2}, {}), ({**one, "rate": 0}, {}),
                             (one, {"granted": time.time()}), (one, {"rate": 1})):
            self.usage(found)
            self.w.learn_rate(self.state(**state))
            self.assertFalse(config.RATES.exists())
        self.usage(one)
        self.w.learn_rate(self.state(high_mem=True))
        self.assertEqual(config.read_json(config.RATES), {"T4-highmem": 1.3})

    def test_balance_is_reused_for_ten_minutes(self):
        usage = self.usage({"balance": 5.0})
        self.assertEqual((self.w.balance(), self.w.balance()), (5.0, 5.0))
        usage.assert_called_once()


class Grant(WatcherCase):
    job = {"id": "4", "gpus": ["T4"], "minutes": 5, "high_mem": False}

    def setUp(self):
        super().setUp()
        self.backend.about.return_value = {"id": "4", "stdout": "/o"}
        self.backend.state.return_value = "PENDING"
        self.backend.split.return_value = "4"
        self.backend.release.return_value = None

    def test_recorded_before_the_job_is_released(self):
        self.backend.release.side_effect = lambda i: self.assertTrue(
            (config.JOBS / "4/job.json").exists())
        self.assertTrue(self.w.grant(self.job, "T4"))
        self.assertEqual(self.w.machines()[0]["session"], "colabq-4")

    def test_earlier_attempts_are_kept(self):
        for _ in range(3):
            self.w.grant({**self.job, "retries": 2}, "T4")
        record = config.read_json(config.JOBS / "4/job.json")
        self.assertEqual((record["retries"], len(record["attempts"])), (2, 2))
        self.assertNotIn("attempts", record["attempts"][1])
        self.backend.about.return_value = {"id": "4", "stdout": "/another"}
        self.w.grant(self.job, "T4")
        self.assertNotIn("attempts", config.read_json(config.JOBS / "4/job.json"))

    def test_renumbered_array_task(self):
        self.backend.split.return_value = "9"
        self.backend.release.return_value = "busy"
        self.assertTrue(self.w.grant(self.job, "T4"))
        self.assertEqual([m["job"] for m in self.w.machines()], ["9"])
        self.assertIn("could not start job 4: busy", self.logged)

    def test_job_that_went_away(self):
        self.backend.state.return_value = "CANCELLED"
        self.assertFalse(self.w.grant(self.job, "T4"))
        self.assertEqual(len(self.w.machines()), 1)
        self.backend.release.assert_not_called()


class Reserve(WatcherCase):
    def test_running_jobs_keep_their_share_of_the_balance(self):
        self.patch(colab, "sessions", dict)
        new = self.patch(colab, "new", mock.Mock(return_value=(colab.Answer.GRANTED, "")))
        self.patch(self.w, "grant", mock.Mock(return_value=True))
        self.w.status = {"balance": 4.0, "balance_at": time.time()}
        config.write_json(config.JOBS / "1/job.json", self.state(minutes=105, granted=time.time()))
        jobs = [{"id": str(i), "gpus": ["T4"], "minutes": 30, "high_mem": False} for i in (2, 3)]
        self.w.round(jobs, 5)
        new.assert_called_once()
        self.assertEqual(self.backend.comment.call_args.args,
                         ("3", "needs 0.9 compute units, balance 4.0, 3.3 kept for running jobs"))


class Orphan(WatcherCase):
    def test_no_answer_is_not_a_machine(self):
        self.patch(colab, "sessions", lambda: None)
        self.assertFalse(self.w.check_orphan({}))


class Tick(WatcherCase):
    def setUp(self):
        super().setUp()
        self.round = self.patch(watcher.Watcher, "round")

    def test_asks_and_then_waits(self):
        self.w.tick()
        self.round.assert_not_called()
        self.backend.held_jobs.return_value = ["job"]
        self.w.tick()
        self.round.assert_called_once_with(["job"], 1)
        self.assertGreaterEqual(self.w.next_try, time.time() + watcher.INTERVAL - 5)
        self.w.tick()
        self.round.assert_called_once()

    def test_paused(self):
        self.w.status["paused"] = "sign in"
        self.patch(colab, "usage", lambda: None)
        self.w.tick()
        self.backend.held_jobs.assert_not_called()

    def test_one_machine_at_a_time(self):
        config.write_json(config.JOBS / "1/job.json", self.state())
        config.write_json(config.JOBS / "2/job.json", self.state(stage="done"))
        tend = self.patch(self.w, "tend")
        learn = self.patch(self.w, "learn_rate")
        self.w.tick()
        tend.assert_called_once()
        learn.assert_called_once()
        self.backend.held_jobs.assert_not_called()


class Main(WatcherCase):
    def setUp(self):
        super().setUp()
        self.patch(watcher.signal, "signal")
        self.patch(watcher, "TICK", 0.01)
        self.patch(watcher, "LOCK_WAIT", 0)
        self.tick = self.patch(watcher.Watcher, "tick")

    def test_second_watcher_leaves(self):
        with open(config.STATE / "watcher.lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            watcher.main()
        self.tick.assert_not_called()

    def test_survives_errors_and_ends_when_idle(self):
        self.tick.side_effect = [OSError("disk"), None, None]
        self.backend.busy.side_effect = [True, False]
        watcher.main()
        self.assertEqual(self.tick.call_count, 3)
        self.assertIn("error: OSError: disk", self.logged)


class Log(Case):
    def test_log(self):
        with captured() as (out, _):
            watcher.log("hi")
        self.assertRegex(out.text(), r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d hi\n$")
        self.assertTrue(os.path.exists(sys.executable))
