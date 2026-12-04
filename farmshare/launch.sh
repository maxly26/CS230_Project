#!/bin/bash
set -eo pipefail
HOST="${FARMSHARE_HOST:-farmshare}"
cd "$(dirname "$0")/.."

flags=""
if [ "$1" = "--submit" ]; then
  flags=" --preflight --submit"
  shift
fi
if [ $# -eq 0 ]; then
  echo "usage: $0 [--submit] <group> [<group> ...]   (groups: see farmshare/submit_manifest.py)" >&2
  exit 1
fi
groups=""
for group in "$@"; do
  groups+=" $(printf %q "$group")"
done

echo "== 1/2 pushing code to $HOST (results/ and logs/ are never sent)"
./farmshare/sync.sh push | tail -n 2

echo "== 2/2 on $HOST: submit_manifest.py$flags$groups"
echo "   (loading TensorFlow on the login node takes a minute or two; its I0000 / WARNING lines are harmless)"
remote="cd ~/CS230_Project && source ~/cs230-env/bin/activate && python -u farmshare/submit_manifest.py$flags$groups"
ssh -t "$HOST" "bash -lc $(printf %q "$remote")"
