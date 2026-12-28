#!/usr/bin/env python3
"""Stands in for `colab`: machines are folders, ssh is a local shell.

$FAKE/answers holds one answer per line for `new`: ok, 503, 412, 400, 429, auth
or timeout. The last one repeats. $FAKE/down makes every connection fail, and
$FAKE/drop_exec the next `exec`, and $FAKE/no_exec every one.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

FAKE = Path(os.environ["FAKE"])
args = sys.argv[1:]
while args[0].startswith("--"):
    args.pop(0)
cmd = args.pop(0)
opt = {}
while args and args[0].startswith("-") and args[0] != "--":
    k = args.pop(0)
    opt[k] = args.pop(0) if k != "--high-mem" else True
if args and args[0] == "--":
    args.pop(0)
with open(FAKE / "calls", "a") as f:
    f.write(json.dumps([time.time(), cmd, opt, args]) + "\n")
name = opt.get("-s", "")
box = FAKE / "machines" / name
API = "Failed to issue request POST https://colab.research.google.com/tun/m/assign?nbh=x: "


def fail(text, code=1):
    print(text, file=sys.stderr)
    sys.exit(code)


if cmd == "new":
    p = FAKE / f"answers.{opt.get('--gpu', 'CPU')}"
    if not p.exists():
        p = FAKE / "answers"
    lines = p.read_text().split()
    answer = lines[0]
    if len(lines) > 1:
        p.write_text("\n".join(lines[1:]))
    print(f"[colab] Creating session '{name}'...")
    if answer == "ok":
        (box / "content").mkdir(parents=True)
        (box / "gpu").write_text(opt.get("--gpu", "CPU"))
        print("[colab] Session READY.")
    elif answer == "412":
        fail("[colab] Allocation refused (precondition failed). This can mean too many")
    elif answer == "400":
        fail("[colab] Backend rejected accelerator 'H100'. You may not have quota")
    elif answer == "auth":
        fail("No valid default credentials found. To authenticate, run:")
    elif answer == "timeout":
        (FAKE / "orphan").touch()
        fail("ReadTimeout: HTTPSConnectionPool: Read timed out.")
    elif answer == "503":
        fail("[colab] Backend returned HTTP 503 while allocating T4. If this is a newly")
    else:
        fail("ColabRequestError: " + API
             + {"429": "Too Many Requests"}[answer])
elif cmd == "usage":
    n = len(list((FAKE / "machines").glob("*")))
    bal = (FAKE / "balance").read_text() if (FAKE / "balance").exists() else "100.00"
    print(f"Current balance: {bal} compute units\nUsage rate: {n * 1.5:.2f}/hr\nActive assignments: {n}")
elif cmd == "sessions":
    for m in (FAKE / "machines").glob("*"):
        print(f"[{m.name}] m-{m.name} | Hardware: T4 | Shape: Standard | Variant: GPU")
    if (FAKE / "orphan").exists():
        print("[?] m-orphan | Hardware: T4 | Shape: Standard | Variant: GPU")
elif cmd == "status":
    if (FAKE / "down").exists():
        fail("ConnectionError")
    if box.exists():
        print(f"[{name}] m-{name} | Hardware: T4 | Shape: Standard | Variant: GPU | Status: IDLE")
    else:
        fail(f"[colab] Session '{name}' not found.")
elif cmd == "stop":
    if (FAKE / "stuck").exists():
        fail("ConnectionError")
    if not box.exists():
        fail(f"[colab] Session '{name}' not found.")
    else:
        subprocess.run(["pkill", "-9", "-f", f"{box}/content/_colabq/"])
        (FAKE / "stopped").mkdir(exist_ok=True)
        box.rename(FAKE / "stopped" / f"{name}.{time.time_ns()}")
    print("[colab] Session terminated.")
elif cmd == "exec":
    if (FAKE / "down").exists() or not box.exists():
        fail("[colab] could not connect")
    if (FAKE / "no_exec").exists():
        fail("RuntimeError: Connection was lost.")
    if (FAKE / "drop_exec").exists():
        (FAKE / "drop_exec").unlink()
        fail("RuntimeError: Connection was lost.")
    subprocess.run(["sh", "-c", '"$0" "$1" >/dev/null 2>&1 &', sys.executable, opt["-f"]],
                   cwd=box / "content", start_new_session=True)
    while box.exists() and not (box / "content/_colabq/exit.json").exists():
        time.sleep(0.2)
elif cmd == "ssh":
    if (FAKE / "down").exists() or not box.exists():
        fail("[colab] WebSocket connection failed", 255)
    env = {k: v for k, v in os.environ.items() if k not in ("API_KEY", "LR")}
    p = subprocess.Popen(["bash", "-c", args[0]], cwd=box / "content", env=env)
    while p.poll() is None:
        if (FAKE / "down").exists() or not box.exists():
            p.kill()
            fail("[colab] dropped", 255)
        time.sleep(0.05)
    sys.exit(p.returncode)
