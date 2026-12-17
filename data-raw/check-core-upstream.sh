#!/bin/bash
# Lists the files of SIRAT-release/src that changed since csrc/core was forked from them.
# Run from SIRAT-py: bash data-raw/check-core-upstream.sh [path to SIRAT-release/src]
up=${1:-../SIRAT-release/src}
status=0
while read -r sum file; do
  if [ ! -f "$up/$file" ]; then
    echo "removed upstream: $file"; status=1
  elif [ "$(sha256sum "$up/$file" | cut -d' ' -f1)" != "$sum" ]; then
    echo "changed upstream: $file"; status=1
  fi
done < <(grep -E '^[0-9a-f]{64}  ' csrc/core/UPSTREAM.md)
for f in "$up"/*.c "$up"/*.h; do
  b=$(basename "$f")
  case "$b" in R_exports.c|init.c) continue ;; esac
  grep -qE "^[0-9a-f]{64}  $b\$" csrc/core/UPSTREAM.md || { echo "new upstream: $b"; status=1; }
done
[ $status -eq 0 ] && echo "csrc/core is in step with $up"
exit $status
