#!/usr/bin/env bash
# Rebuild the Vue Flow bundle of the pipeline editor (src/breathlab/ui/flow/lib/).
# npm runs in a cache folder outside the project: node_modules must not land in a
# synced folder (Nextcloud). Versions are pinned in frontend/flow/package-lock.json.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
work="${XDG_CACHE_HOME:-$HOME/.cache}/breathlab/flow-build"
mkdir -p "$work/src"
cp "$here"/frontend/flow/{package.json,package-lock.json,rollup.config.mjs,copy-css.mjs} "$work/"
cp "$here"/frontend/flow/src/index.mjs "$work/src/"
out="$here/src/breathlab/ui/flow/lib/"
sed -i "s#\.\./\.\./src/breathlab/ui/flow/lib/#$out#" "$work/rollup.config.mjs" "$work/copy-css.mjs"
cd "$work"
npm ci --no-audit --no-fund --ignore-scripts
npm run build
# licence texts of everything bundled (MIT / ISC; required next to the minified code)
out_file="$out/THIRD_PARTY_LICENSES.txt"
: > "$out_file"
npm ls --omit=dev --all --parseable 2>/dev/null | tail -n +2 | sort -u | while read -r dir; do
  name=$(node -p "require('$dir/package.json').name + '@' + require('$dir/package.json').version")
  licence=$(node -p "require('$dir/package.json').license || ''")
  file=$(ls "$dir" | grep -iE '^(licen[cs]e|copying)' | head -1 || true)
  [ -s "$out_file" ] && printf '\n' >> "$out_file"
  printf '=== %s (%s) ===\n' "$name" "$licence" >> "$out_file"
  if [ -n "$file" ]; then cat "$dir/$file" >> "$out_file"; else echo "(no licence file in the package)" >> "$out_file"; fi
done
