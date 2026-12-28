"""Run the user's own command when a job starts or ends."""

import os
import subprocess

from . import config


def send(job_id, name, state, note="", output=""):
    """Run notify_cmd from settings.json, if there is one, without waiting for it.

    Args:
        job_id: The job's ID.
        name: The job's name.
        state: RUNNING, PENDING for a retry, or how the job ended.
        note: More about the state, or "".
        output: The path of the job's output.
    """
    command = config.read_json(config.SETTINGS, {}).get("notify_cmd")
    if not command or not isinstance(command, str):
        return
    env = {**os.environ, "COLABQ_JOB_ID": str(job_id), "COLABQ_JOB_NAME": name or "",
           "COLABQ_JOB_STATE": state, "COLABQ_JOB_NOTE": note or "",
           "COLABQ_JOB_OUTPUT": output or ""}
    try:
        with open(config.STATE / "notify.log", "a") as log:
            subprocess.Popen(["/bin/sh", "-c", command], env=env, cwd="/",
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                             start_new_session=True)
    except OSError:
        pass
