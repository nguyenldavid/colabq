# Changelog

## 0.1.0 (unreleased)

First version.

- Queue for Colab GPUs on macOS and Linux, without a server
- Slurm edition for Ubuntu 26.04
- Arrays, dependencies, GPU fallback, interactive shell
- Hugging Face downloads and regular uploads, using the sign-in of the `hf` command
- Cost estimate before each job
- `--retries`: jobs that lose their machine wait for another and get their saved
  files back
- `colabq show`: attempts, git commit and software of each job
- Progress: `tqdm` and Keras bars in `status`, `show` and `logs`, bars for uploads and
  downloads, and `status --watch`
- `colabq fetch` downloads what `--save` uploaded, and `--max-file` brings larger files
  back without a bucket
- Submitting checks the script's syntax and its Hugging Face addresses
- `--pip` installs a requirements file, and submitting checks that its versions fit
  together
- `--retries` also covers machines on which the script never started
- `colabq show` lists the packages a job changed
- `notify_cmd` runs a command of yours when a job starts or ends
- `--test-only`, `--dependency=singleton`, and units per hour in `status`
- A connection lost while a job starts no longer fails the job
- Machines release themselves if nobody collects the results
