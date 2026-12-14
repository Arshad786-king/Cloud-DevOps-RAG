#!/usr/bin/env bash
# linux_commands.sh
# Safe, read-only Linux examples for beginners.
# This script only reads information. It does not change files or services.
# Run it on a test machine: bash linux_commands.sh

set -euo pipefail

echo "== System information =="
uname -a                 # kernel and architecture
whoami                   # current user
hostname                 # machine name

echo
echo "== Current directory =="
pwd                      # print working directory
ls -la                   # list all files with permissions

echo
echo "== Disk and memory =="
df -h                    # free space per filesystem
free -h                  # memory usage (not on macOS)

echo
echo "== Listening ports =="
ss -tulpn 2>/dev/null || netstat -tulpn 2>/dev/null || echo "ss/netstat not available"

echo
echo "== Search example =="
# Search the current folder for lines that contain "TODO".
# -r recursive, -n line numbers, -i ignore case.
grep -rni "TODO" . --include="*.md" | head -n 5 || echo "No TODO lines found"

echo
echo "== Log example =="
# Show the last 5 lines of a log file if it exists.
LOG_FILE="/var/log/syslog"
if [ -f "$LOG_FILE" ]; then
  tail -n 5 "$LOG_FILE"
else
  echo "$LOG_FILE not found - skipping"
fi

echo
echo "Done. Every command in this script is read-only."
