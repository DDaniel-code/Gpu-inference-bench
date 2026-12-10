#!/bin/bash
# Put a Python environment and the Python it was made with into one archive file.
#
#   bash cluster/slurm/pack_env.sh ENV_DIR PACK_FILE
#
# Why: an environment is tens of thousands of small files. A job that read them one by one from
# shared storage during a slow hour spent 41 of its 60 minutes on that and measured nothing. One
# large file is what shared storage reads fast, so a job reads the archive and unpacks it onto the
# node's own disk (local_env.sh).
#
# The archive holds ENV_DIR's last directory name and, next to it, the directory of the Python the
# environment points to. Its name is written to ENV_DIR/.base-python so that local_env.sh can make
# the unpacked environment use the unpacked Python.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: pack_env.sh ENV_DIR PACK_FILE" >&2; exit 1; }
ENV_DIR=$(cd "$1" && pwd)
PACK=$2
[ -f "$ENV_DIR/pyvenv.cfg" ] || { echo "$ENV_DIR is not a Python environment (no pyvenv.cfg)" >&2; exit 1; }

# follow the links from bin/python to the real file; its directory's parent is the Python to take along
real=$ENV_DIR/bin/python
for _ in 1 2 3 4 5 6 7 8; do
  [ -L "$real" ] || break
  target=$(readlink "$real")
  case $target in /*) real=$target ;; *) real=$(dirname "$real")/$target ;; esac
done
BASE=$(cd "$(dirname "$real")/.." && pwd -P)
[ -x "$BASE/bin/$(basename "$real")" ] || { echo "cannot find the Python behind $ENV_DIR/bin/python" >&2; exit 1; }
case $BASE in "$ENV_DIR"|"$ENV_DIR"/*|/|/usr|/usr/local) echo "the environment's Python is $BASE: nothing to take along" >&2; exit 1 ;; esac

printf '%s\n%s\n' "$(basename "$BASE")" "$(basename "$real")" > "$ENV_DIR/.base-python"
mkdir -p "$(dirname "$PACK")"
tar -cf "$PACK.part" -C "$(dirname "$ENV_DIR")" "$(basename "$ENV_DIR")" -C "$(dirname "$BASE")" "$(basename "$BASE")"
mv "$PACK.part" "$PACK"
echo "packed $(basename "$ENV_DIR") and $(basename "$BASE") into $(basename "$PACK"): $(du -k "$PACK" | cut -f1) KiB"
