"""Where jobs wait.

Both modules offer the same functions to the watcher: held_jobs, state, about,
cancelled, comment, set_gpus, cancel, hold, release, split. The launcher uses
requeue, and the command uses describe.
"""

from .. import config


def current():
    """Return the module for the queue chosen with COLABQ_BACKEND."""
    if config.BACKEND == "slurm":
        from . import slurm

        return slurm
    from . import local

    return local
