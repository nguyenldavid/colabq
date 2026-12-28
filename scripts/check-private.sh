#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
patterns=$(mktemp); found=$(mktemp)
trap 'rm -f "$patterns" "$found"' EXIT
cat > "$patterns" <<'F'
hf_[A-Za-z0-9]{30,}
gh[pousr]_[A-Za-z0-9]{30,}
AIza[A-Za-z0-9_-]{30,}
ya29\.[A-Za-z0-9_-]{20,}
sk-[A-Za-z0-9_-]{30,}
AKIA[A-Z0-9]{16}
BEGIN [A-Z ]*PRIVATE KEY
F
if [ -f local/private-terms.txt ]; then grep -v '^$' local/private-terms.txt >> "$patterns"; fi

search() { grep -inE -f "$patterns" | sed "s|^|$1: |" >> "$found" || true; }
while IFS= read -r -d '' f; do
  [ -f "$f" ] && search "$f" < "$f"
done < <(git ls-files -z --cached --others --exclude-standard)
if git rev-parse -q --verify HEAD >/dev/null; then
  git log --all -p --format='%an %ae %cn %ce %B' | search history
fi
for f in dist/*.tar.gz; do [ -f "$f" ] && tar xzOf "$f" | search "$f"; done
for f in dist/*.whl; do [ -f "$f" ] && unzip -p "$f" | search "$f"; done
if [ -s "$found" ]; then cat "$found"; echo "Found private terms." >&2; exit 1; fi
echo "Nothing private found."
