#!/usr/bin/env bash
set -euo pipefail
SESSION="${SESSION:-exp14}"
GPU="${GPU:-T4}"
COLAB="${COLAB:-$HOME/.local/bin/colab}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export PATH="$HOME/.local/bin:$PATH"
"$COLAB" sessions || true
if ! "$COLAB" status -s "$SESSION" >/dev/null 2>&1; then
  "$COLAB" new -s "$SESSION" --gpu "$GPU"
fi
"$COLAB" status -s "$SESSION"
"$COLAB" ssh -s "$SESSION" -- bash -lc 'mkdir -p /content/exp14/results && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; free -b; df -B1 /content; uname -a; python3 --version; gcc --version | head -1; ls -la /dev/fuse 2>&1; mount | grep -E "nfs|fuse" || true'
"$COLAB" upload -s "$SESSION" "$HERE/harness.py" /content/exp14/harness.py
"$COLAB" upload -s "$SESSION" "$HERE/remote_baseline.py" /content/exp14/remote_baseline.py
"$COLAB" upload -s "$SESSION" "$HERE/cleanup.sh" /content/exp14/cleanup.sh
"$COLAB" ssh -s "$SESSION" -- bash -lc 'cd /content/exp14 && python3 harness.py synthetic --cache-root /content/exp14/.cache-synthetic --cap-mb 64 --reserve-gb 20 --trials 0'
echo "session provisioned; run remote phases manually per REPORT.md commands"
