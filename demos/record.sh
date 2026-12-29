#!/usr/bin/env bash
# Record the README's demos on a real Colab T4. This uses compute units: about
# 1 in all, at most 7. Needs asciinema 3, agg, and a queue with nothing in it.
# Usage: demos/record.sh [SCENE...]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${ROOT:-/tmp/colabq-demo}
[ $# -gt 0 ] || set -- quickstart data queue shell inspect
mkdir -p "$root"
[ -d "$root/mnist" ] || cp -R "$here/mnist" "$root/mnist"
export COLABQ_STATE="$root/state" COLABQ_INTERVAL="${COLABQ_INTERVAL:-120}"
export PATH="$here/../.venv/bin:$PATH"
cd "$root/mnist"
for scene in "$@"; do
  asciinema rec --quiet --headless --overwrite --window-size 100x26 --capture-env TERM \
    -c "python '$here/play.py' $scene" "$root/$scene.cast"
  python "$here/shorten.py" "$root/$scene.cast" "${OUT:-$here}/$scene.cast"
  agg --quiet --theme github-dark --font-size 14 --fps-cap 10 --idle-time-limit 3 \
    "${OUT:-$here}/$scene.cast" "${OUT:-$here}/$scene.gif"
done
