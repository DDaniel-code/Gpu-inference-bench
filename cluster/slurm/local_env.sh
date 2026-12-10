#!/bin/bash
# Unpack an environment archive (pack_env.sh) onto the node's own disk and print the directory to use.
#
#   ENV_DIR=$(bash cluster/slurm/local_env.sh PACK_FILE DEST_DIR [LIMIT_SECONDS])
#
# Only the directory goes to standard output; what happened goes to standard error.
# Exit codes:
#   0  the printed directory is ready
#   2  there is no archive, or no room for it: the caller may use the environment on shared storage
#   3  the archive could not be read in LIMIT_SECONDS (default 600): the storage is too slow to work
#      with, and the caller should stop instead of spending its time limit on waiting
set -uo pipefail
[ $# -ge 2 ] || { echo "usage: local_env.sh PACK_FILE DEST_DIR [LIMIT_SECONDS]" >&2; exit 1; }
PACK=$1 DEST=$2 LIMIT=${3:-600}
say() { echo "local_env: $*" >&2; }

[ -f "$PACK" ] || { say "no archive at the given path"; exit 2; }
mkdir -p "$DEST" 2>/dev/null || { say "cannot make the directory on the node's disk"; exit 2; }
need=$(( $(du -k "$PACK" | cut -f1) * 12 / 10 ))
free=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
[ "${free:-0}" -ge "$need" ] || { say "not enough room: $need KiB needed, ${free:-0} KiB free"; exit 2; }

LIMITED=""
[ "$LIMIT" -gt 0 ] && command -v timeout >/dev/null 2>&1 && LIMITED="timeout $LIMIT"
t0=$SECONDS
$LIMITED tar -xf "$PACK" -C "$DEST"
rc=$?
took=$((SECONDS - t0))
if [ $rc -eq 124 ]; then say "the archive was not unpacked in $LIMIT s"; rm -rf "$DEST"; exit 3; fi
if [ $rc -ne 0 ]; then say "tar failed with code $rc"; rm -rf "$DEST"; exit 2; fi

cfg=$(ls "$DEST"/*/pyvenv.cfg 2>/dev/null | head -1)
[ -n "$cfg" ] || { say "the archive holds no environment"; rm -rf "$DEST"; exit 2; }
ENV_DIR=$(dirname "$cfg")
{ read -r base; read -r exe; } < "$ENV_DIR/.base-python" 2>/dev/null || true
if [ -n "${base:-}" ] && [ -n "${exe:-}" ] && [ -x "$DEST/$base/bin/$exe" ]; then
  # the unpacked environment uses the unpacked Python, not the one on shared storage
  ln -sfn "$DEST/$base/bin/$exe" "$ENV_DIR/bin/python"
  grep -v '^home *=' "$cfg" > "$cfg.new" && echo "home = $DEST/$base/bin" >> "$cfg.new" && mv "$cfg.new" "$cfg"
else
  say "the archive holds no Python of its own: the unpacked environment keeps using the shared one"
fi
say "unpacked $(du -k "$PACK" | cut -f1) KiB in $took s"
echo "$ENV_DIR"
