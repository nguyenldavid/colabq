# Contributing

Bug reports and small fixes are welcome. For a larger change, open an issue first.
colabq is meant to stay small: one dependency, no database and no web page.

## Set up

```bash
git clone https://github.com/nguyenldavid/colabq
cd colabq
uv venv && uv pip install -e '.[server]' --group dev
```

## Test

The tests use a stand-in for Colab. They need no account and cost nothing.

```bash
.venv/bin/ruff check .
.venv/bin/pytest tests/unit    # under a minute
.venv/bin/pytest --cov         # everything, about 3 minutes
```

`--cov` reports coverage through `pytest-cov`. CI runs the same tests on every
push, in parallel, and sends the result to Codecov.

For the Slurm edition, on a machine with it installed:

```bash
sudo systemctl stop colab-watcher
COLABQ_BACKEND=slurm /opt/colabq/bin/python tests/test_queue.py
sudo systemctl start colab-watcher
```

## Rules for changes

- Write commit messages as [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/),
  for example `fix(sync): keep empty folders`.
- Write docstrings in [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings).
  Ruff checks them. Explain the code there and not in comments.
- Keep to [Colab's terms](docs/colab-terms.md). Changes that hide activity, avoid
  idle timeouts, use several accounts or let other people use an account won't be
  accepted.
- A change that can start or keep a Colab machine needs a test showing that the
  machine is stopped.
- Before raising the Colab CLI version, run the unit tests with it. One test drives
  the real CLI against recorded kinds of answers.

## Release

1. Set the version in `src/colabq/__init__.py` and the date in `CHANGELOG.md`.
2. Run `scripts/check-private.sh`. It looks for secrets, and for your own terms if
   you list them in `local/private-terms.txt`.
3. Publish a GitHub release with the tag `vX.Y.Z`. The *Publish to PyPI* workflow
   builds and uploads the package.

PyPI has to know the workflow once: add a
[trusted publisher](https://docs.pypi.org/trusted-publishers/) with the workflow
`release.yml` and the environment `pypi`.
