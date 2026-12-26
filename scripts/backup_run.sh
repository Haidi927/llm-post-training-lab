#!/usr/bin/env bash
set -euo pipefail
# Archive a named run (including checkpoints) to a user-provided staging location.
# Transfer the archive OFF the rental server separately before releasing it.
[[ $# -eq 2 ]] || { echo "Usage: $0 RUN_DIR NEW_ARCHIVE.tar.gz"; exit 2; }
[[ -d "$1" && ! -e "$2" ]] || { echo "Invalid run directory or archive already exists"; exit 2; }
run="$(cd "$1" && pwd -P)"
archive="$(realpath -m "$2")"
case "$archive" in "$run"/*) echo "Archive must be outside run directory"; exit 2;; esac
tar -czf "$archive" -C "$(dirname "$run")" "$(basename "$run")"
tar -tzf "$archive" >/dev/null
sha256sum "$archive"
echo "Transfer archive to your Mac or durable storage before releasing instance."
