# Contributing

Bug reports and small fixes are welcome. For a larger change, open an issue first, so
that you don't build something that can't be merged. colabq is meant to stay small:
one dependency, no database and no web page.

Report security problems as described in [SECURITY.md](SECURITY.md), not in an issue.

## Set up

You need Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/nguyenldavid/colabq
cd colabq
uv venv && uv pip install -e '.[server]' --group dev
```

[How it works](docs/design.md) explains the parts and what happens when one fails.
Read it before you change the watcher, the launcher or the runner.

## Test

The tests use a stand-in for Colab. They need no account and cost nothing.

```bash
.venv/bin/ruff check .
.venv/bin/pytest tests/unit    # about a minute
.venv/bin/pytest --cov         # everything, a few minutes
```

CI runs the same tests on Linux with Python 3.12 and 3.14, and the queue on a real
Slurm. Codecov expects tests for at least 80% of the lines you change. CI does not
test macOS by default, so say in the pull request if you did.

For the Slurm edition, on a machine with it installed:

```bash
sudo systemctl stop colab-watcher
COLABQ_BACKEND=slurm /opt/colabq/bin/python tests/test_queue.py
sudo systemctl start colab-watcher
```

Writing tests:

- A bug fix comes with a test that fails without it.
- Unit tests go in `tests/unit`, in the file named after the module. Use `Case` from
  `helpers.py`, which keeps them away from your real queue.
- Use `tests/test_queue.py` only for what needs several processes. It is slow.
- Don't wait for real time to pass if you can patch the clock.
- Stop every process a test starts. To look for leftovers after a run:
  `pgrep -fl 'colabq|vm_runner'`. Your own queue's watcher may be in that list.

## Code style

`ruff check` enforces most of this. Its rules are in `pyproject.toml`.

- [PEP 8](https://peps.python.org/pep-0008/), with lines of up to 100 characters.
  Names say what a thing is, and short functions are better than long ones.
- [PEP 257](https://peps.python.org/pep-0257/) docstrings in
  [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings),
  on every module, class and function outside the tests.
- Explain the code in docstrings and not in comments. Say why, where that is not plain
  from the code.
- Types are described in docstrings. The code has no annotations, so don't add them to
  single functions.
- Catch the exceptions you expect, by name. The few places that catch `Exception` keep
  a long-running process alive.
- Pass commands to `subprocess` as a list, never as one string for a shell, and give
  those that use the network a timeout.
- `vm_runner.py` runs on Colab by itself. It may use the standard library only.
- Messages to the user are short, and say what to do next.

A docstring looks like this. Leave out the sections that don't apply, and use one line
if that says it all.

```python
def stop(name, timeout=120):
    """Stop a machine.

    Args:
        name: The session name.
        timeout: Seconds to wait before giving up.

    Returns:
        True once the machine is confirmed gone.

    Raises:
        OSError: The Colab CLI could not be started.
    """
```

## Rules for changes

- Keep to [Colab's terms](docs/colab-terms.md). Changes that hide activity, avoid
  idle timeouts, use several accounts or let other people use an account won't be
  accepted.
- A change that can start or keep a Colab machine needs a test showing that the
  machine is stopped.
- Never print, log or commit a secret, or put one on a command line.
- Write files that another process reads with `config.write_json` or
  `config.write_secret`. They replace the file in one step.
- Before raising the Colab CLI version, run the unit tests with it. One test drives
  the real CLI against recorded kinds of answers.
- Ask before adding a dependency.

### Work in the background

The watcher and launcher run for hours on somebody's laptop.

- Don't start a process on every look at the queue. Starting the Colab CLI takes about
  a second of CPU time. See [Load on your computer](docs/design.md#load-on-your-computer).
- Wait longer after each failure, up to a limit. Never retry at a fixed short interval.
- Wait for an event, such as output from a process, where you can. Otherwise sleep.
- Don't read the whole history again if nothing changed.
- Every loop needs a way to end, also if its files are deleted.

## Commits

Write messages as [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

```
fix(watcher): wait longer after each failed clean-up

A machine that would not stop was tried again every 10 seconds. Each try
starts up to six processes.

Fixes #12
```

| Type | For |
|---|---|
| `feat` | Something new for users |
| `fix` | A bug |
| `perf` | The same result with less work |
| `refactor` | Code that changes without a change in behavior |
| `test`, `docs` | Only tests, or only documentation |
| `build`, `ci`, `chore` | Packaging, workflows, and the rest |

- The scope is optional. Use the module or part: `watcher`, `launcher`, `sync`, `slurm`.
- Write the first line as an instruction, in lower case, without a full stop, and in
  at most 72 characters.
- Use the body for why. The diff shows what.
- Mark a breaking change with `!`, as in `feat(cli)!: rename --follow`, and describe it
  in a `BREAKING CHANGE:` footer.
- Put one change in each commit. The tests should pass at every commit.

## Pull requests

1. Fork the repository, and make a branch from `main` named after the change, such as
   `fix/watcher-backoff`.
2. Keep to one topic. Put clean-ups you come across in a pull request of their own.
3. Add a line to `CHANGELOG.md` if users will notice the change, and update `docs/` and
   the README if they no longer fit.
4. Run ruff and all the tests.
5. Give the pull request a title in the form of a commit message. In the description, say:
   - what was wrong or missing, with a link to the issue
   - what you changed, and what you decided against
   - how you tested it, including the system and Python version
   - numbers from before and after, if it is about speed
   - a screenshot or the output, if it changes what users see
6. Open it as a draft if it is not ready for review.
7. Answer review comments with new commits, so that the changes are easy to follow. CI
   has to pass before a merge.

You are responsible for what you submit, also if a tool wrote it: read it, and be able to
explain it. By contributing you agree that your work is under the project's
[Apache 2.0 license](LICENSE).

## Release

1. Set the version in `src/colabq/__init__.py`, following
   [Semantic Versioning](https://semver.org) and
   [PEP 440](https://peps.python.org/pep-0440/), and the date in `CHANGELOG.md`.
2. Run `scripts/check-private.sh`. It looks for secrets, and for your own terms if
   you list them in `local/private-terms.txt`.
3. Publish a GitHub release with the tag `vX.Y.Z`. The *Publish to PyPI* workflow
   builds and uploads the package.

PyPI has to know the workflow once: add a
[trusted publisher](https://docs.pypi.org/trusted-publishers/) with the workflow
`release.yml` and the environment `pypi`.
