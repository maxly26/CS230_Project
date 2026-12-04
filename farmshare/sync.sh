#!/bin/bash
SUNET="your_sunet_id"
HOST="${FARMSHARE_HOST:-farmshare}"
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"

case "$1" in
  push)
    rsync -av --exclude results/ --exclude logs/ --exclude backups/ --exclude figures/ --exclude .git/ \
      --exclude __pycache__/ --exclude '*.pdf' "$PROJECT/" "$HOST:CS230_Project/"
    ;;
  pull)
    mkdir -p "$PROJECT/results/runs"
    rsync -av --include='/*/' --exclude='/*' "$HOST:CS230_Project/results/" "$PROJECT/results/"
    rsync -av --exclude='*/' "$HOST:CS230_Project/results/" "$PROJECT/results/runs/"
    rsync -av "$HOST:CS230_Project/logs" "$PROJECT/"
    ;;
  *)
    echo "usage: ./farmshare/sync.sh push    send the code to FarmShare"
    echo "       ./farmshare/sync.sh pull    bring results and logs back to the laptop"
    echo "                                   (loose run files from FarmShare's results/ go into results/runs/)"
    ;;
esac
