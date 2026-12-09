#!/usr/bin/env bash
#
# touch_all_files.sh
# ------------------
# Recursively "touches" every file under a directory so that last-modified
# timestamps stay recent and the filesystem's inactivity-based cleanup
# (e.g. HPC scratch purge policies) does not delete them.
#
# Designed to be run once every 30 days -- from crontab, from a scheduled
# batch job, or by hand.
#
# Usage:
#   ./touch_all_files.sh [TARGET_DIR]
#
# Default TARGET_DIR: /ec/res4/scratch/ecme4047
#
# Notes:
#   * Directories are touched as well (some purge policies look at them too).
#   * Symlinks are NOT followed (-P), so nothing outside TARGET_DIR is touched
#     even if it contains symlinks pointing elsewhere.
#   * Zero-byte files are skipped unless --include-empty is given: an empty
#     file left by an interrupted run can be mistaken for a truncation and is
#     often not worth resurrecting. Flip the flag if your site counts them.
#   * Nothing is written into the files at any point, so content is untouched.
#
set -uo pipefail

TARGET_DIR="/ec/res4/scratch/ecme4047"
INCLUDE_EMPTY=0
LOG_FILE="${HOME}/ALBATROSS_code/bash/touch_all_files.log"

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS] [TARGET_DIR]

  TARGET_DIR           Directory to touch (default: ${TARGET_DIR})
  -i, --include-empty  Also touch zero-byte files (default: skip them)
  -l, --log FILE       Log file (default: \$HOME/touch_all_files.log)
  -n, --dry-run        Print what would be touched, change nothing
  -h, --help           This message

Exit codes: 0 = ok, 1 = target missing/not a directory, 2 = bad option
EOF
}

ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        -i|--include-empty) INCLUDE_EMPTY=1 ;;
        -l|--log)           shift; LOG_FILE="${1:?--log needs a filename}" ;;
        -n|--dry-run)       DRY_RUN=1 ;;
        -h|--help)          usage; exit 0 ;;
        -*)                 echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
        *)                  ARGS+=("$1") ;;
    esac
    shift
done
DRY_RUN="${DRY_RUN:-0}"
if [ "${#ARGS[@]}" -gt 0 ]; then TARGET_DIR="${ARGS[0]}"; fi

# --- sanity checks -----------------------------------------------------------
if [ ! -e "$TARGET_DIR" ]; then
    echo "ERROR: target does not exist: $TARGET_DIR" >&2
    exit 1
fi
if [ ! -d "$TARGET_DIR" ]; then
    echo "ERROR: target is not a directory: $TARGET_DIR" >&2
    exit 1
fi
if [ ! -r "$TARGET_DIR" ]; then
    echo "ERROR: target is not readable: $TARGET_DIR" >&2
    exit 1
fi

log() {
    printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LOG_FILE"
}

START_TIME=$(date '+%Y-%m-%d %H:%M:%S')
log "--- start: dir=${TARGET_DIR} dry_run=${DRY_RUN} user=$(id -un) host=$(hostname) ---"

# --- touch files -------------------------------------------------------------
touched=0
skipped_empty=0
touched_dirs=0

do_touch() {
    if [ "$DRY_RUN" -eq 1 ]; then
        printf 'would touch: %s\n' "$1"
    else
        touch -c -- "$1"
    fi
}

# -P: do not follow symlinks (keeps the walk inside TARGET_DIR)
while IFS= read -r -d '' file; do
    if [ "$INCLUDE_EMPTY" -eq 0 ] && [ ! -s "$file" ]; then
        skipped_empty=$((skipped_empty + 1))
        continue
    fi
    do_touch "$file"
    touched=$((touched + 1))
done < <(find "$TARGET_DIR" -type f -print0)

# touch the directory entries themselves, deepest first
while IFS= read -r -d '' dir; do
    do_touch "$dir"
    touched_dirs=$((touched_dirs + 1))
done < <(find "$TARGET_DIR" -depth -type d -print0)

# --- summary -----------------------------------------------------------------
END_TIME=$(date '+%Y-%m-%d %H:%M:%S')
MSG="done: files_touched=${touched} dirs_touched=${touched_dirs} empty_skipped=${skipped_empty} finished=${END_TIME}"
echo "$MSG"
log "--- $MSG ---"

# Let the scheduler surface the log if it wants it
exit 0

