#!/usr/bin/env bash
# Backs up the DHRA database and the stored document copies into one dated archive.
# Usage: ./backup.sh /path/to/backup/folder
# Reads the database settings from .env. Run it daily (for example from cron) and copy the
# archives to separate storage. Keeps the last 30 archives in the folder.
set -euo pipefail
DEST="${1:?Give the backup folder, e.g. ./backup.sh /home/dhra/backups}"
cd "$(dirname "$0")"
set -a; . ./.env; set +a
STAMP="$(date +%Y-%m-%d_%H%M)"
WORK="$(mktemp -d)"
mysqldump --single-transaction --default-character-set=utf8mb4 \
  -h "${DB_HOST:-localhost}" -P "${DB_PORT:-3306}" -u "$DB_USER" -p"$DB_PASSWORD" "$DB_NAME" > "$WORK/database.sql"
cp -r "${STORAGE_DIR:-researchers}" "$WORK/documents"
mkdir -p "$DEST"
tar -czf "$DEST/dhra-backup-$STAMP.tar.gz" -C "$WORK" .
rm -rf "$WORK"
ls -1t "$DEST"/dhra-backup-*.tar.gz | tail -n +31 | xargs -r rm --
echo "Backup written: $DEST/dhra-backup-$STAMP.tar.gz"
