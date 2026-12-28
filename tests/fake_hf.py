#!/usr/bin/env python3
"""Stands in for `hf`: buckets are folders under $FAKE/buckets."""
import json
import os
import shutil
import sys
from pathlib import Path

FAKE = Path(os.environ["FAKE"])
a = sys.argv[1:]
if a == ["auth", "token"]:
    print((FAKE / "token").read_text())
elif a[:2] == ["buckets", "sync"]:
    src, dest = [Path(str(FAKE / "buckets" / x[len("hf://buckets/"):])
                 if x.startswith("hf://") else x) for x in a[2:4]]
    if "readonly" in str(dest):
        sys.exit("403 Forbidden")
    if "--dry-run" in a:
        print('{"type": "header"}')
        for p in src.rglob("*"):
            if p.is_file():
                print(json.dumps({"type": "operation", "action": "download", "path": p.name,
                                  "size": p.stat().st_size}))
        sys.exit()
    shutil.copytree(src, dest, dirs_exist_ok=True)
elif a[0] == "download":
    dest = Path(a[a.index("--local-dir") + 1])
    (dest / "data.txt").write_text(f"{a[1]} token={'yes' if os.environ.get('HF_TOKEN') else 'no'}\n")
