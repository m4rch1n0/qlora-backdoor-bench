#!/usr/bin/env bash
# Versioned, encrypted backup of the whole repository (docs, logs, results, data, environment,
# checkpoints, local working notes and git history) with restic.
#
# Configuration is local and never committed: ~/.config/llm-infection-bench/backup.env must set
#   RESTIC_REPOSITORY      path of the restic repository (on a different physical disk)
#   RESTIC_PASSWORD_FILE   file holding the repository password (mode 600)
#   BACKUP_MOUNTPOINT      mount point that must be mounted before backing up (optional)
#
# Usage: scripts/backup.sh [tag]     e.g. scripts/backup.sh after-run   (default tag: manual)
# Run after every queue job (training/generation) and daily from cron. Exit code != 0 on failure.
set -euo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:${PATH:-}"   # cron runs with a minimal PATH; restic may live in /usr/local/bin

CONF="${HOME}/.config/llm-infection-bench/backup.env"
[[ -f "$CONF" ]] || { echo "backup: missing $CONF" >&2; exit 2; }
# shellcheck source=/dev/null
source "$CONF"
export RESTIC_REPOSITORY RESTIC_PASSWORD_FILE

if [[ -n "${BACKUP_MOUNTPOINT:-}" ]] && ! mountpoint -q "$BACKUP_MOUNTPOINT"; then
    echo "backup: $BACKUP_MOUNTPOINT is not mounted, nothing written" >&2
    exit 3
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${1:-manual}"

echo "backup: $(date -Is) tag=$TAG source=$REPO_DIR"
restic backup "$REPO_DIR" \
    --tag llm-infection-bench --tag "$TAG" \
    --exclude '__pycache__' --exclude '*.pyc' \
    --one-file-system
restic snapshots --compact --latest 1
