# Colab's terms and colabq

This page is a summary by the authors of colabq, not legal advice. It is based
on the [Colab terms](https://research.google.com/colaboratory/tos_v6.html) dated
August 13, 2026 and the [Colab FAQ](https://research.google.com/colaboratory/faq.html),
read on December 28, 2026. Both can change. Read them yourself.

**Neither document mentions job queues.** They don't allow them by name and don't
forbid them. Google has not reviewed or approved colabq. Google can limit or end
Colab access at any time, and using this tool is your decision.

## What the rules say and what colabq does

| Rule | What colabq does |
|---|---|
| Colab may be used only as Google authorises | Uses only Google's published [Colab CLI](https://github.com/googlecolab/google-colab-cli), its sign-in and its commands |
| SSH and similar remote control are not allowed without a positive compute unit balance | Asks for a machine only when it can read your balance, and the balance is above zero and covers the job |
| Idle machines time out | Runs your script inside a notebook cell, which ends when the script does. It sends no keep-alive signals. An idle `colabq shell` can be reclaimed by Colab |
| Usage limits apply, and working around them with several accounts is not allowed | Uses one account and one machine at a time by default. Tries each GPU type once per round, at least 2 minutes apart, and waits up to 30 minutes after Colab refuses |
| Colab can end a session at any time, and gives priority to interactive use | A job whose machine is taken away ends there. Only if you ask with `--retries`, it waits in the queue again, with the same pauses and limits as any other job, at most 5 times |
| You may not share your account, or sell or provide access to Colab to others | Runs for one user. The Slurm edition refuses jobs from anyone but its owner |

## What remains your responsibility

- Use your own account, and don't offer colabq to others as a service. A shared
  lab login in front of one Colab account is access for third parties.
- Don't run what Colab forbids on any machine. The FAQ lists file hosting and web
  services unrelated to interactive computing, torrents, connecting to remote
  proxies, cryptocurrency mining, denial-of-service attacks, password cracking,
  deepfakes, and ways around its abuse detection.
- Colab says it gives priority to people actively working in a notebook. Long
  unattended jobs may be stopped or refused.
- Neither document mentions running a job again after Colab ends its session. Colab
  may have ended it on purpose. If your jobs are stopped again and again, use fewer
  retries or another service.
- Your balance can run out during a job, for example if something else uses it.
  The free rules then apply again and Colab may end the session.

If you need guaranteed machines or unattended workloads, Google suggests
[Colab Enterprise](https://cloud.google.com/colab/docs).
