#!/usr/bin/env bash
set -u
BACKEND="${1:?backend fuse|nfs}"
REPO_ID="${2:?repo}"
REVISION="${3:?revision}"
CACHE_BYTES="${4:?cache bytes}"
TRIALS="${5:-3}"
MAX_FILES="${6:-2}"
RANGE_MB="${7:-4}"
LABEL="${8:?label}"
export PATH=/content/exp14/bin:$PATH
ROOT=/content/exp14
MNT="$ROOT/mnt-$LABEL"
CACHE="$ROOT/cache-$LABEL"
mkdir -p "$MNT" "$CACHE" "$ROOT/raw"
for i in $(seq 1 "$TRIALS"); do
  hf-mount stop "$MNT" >/dev/null 2>&1 || true
  fusermount3 -u "$MNT" >/dev/null 2>&1 || true
  umount "$MNT" >/dev/null 2>&1 || true
  sleep 1
  rm -rf "$CACHE"
  mkdir -p "$CACHE" "$MNT"
  FREE_BEFORE=$(df -B1 /content | awk 'NR==2{print $4}')
  if [ "$BACKEND" = "fuse" ]; then
    timeout 60 hf-mount start --fuse --fuse-owner-only --metrics-addr 127.0.0.1:9100 --cache-dir "$CACHE" --cache-size "$CACHE_BYTES" --cache-mode chunk repo "$REPO_ID" "$MNT" --revision "$REVISION" > "$ROOT/raw/mount-$LABEL-t$i.log" 2>&1
  else
    timeout 60 hf-mount start --metrics-addr 127.0.0.1:9100 --cache-dir "$CACHE" --cache-size "$CACHE_BYTES" --cache-mode chunk repo "$REPO_ID" "$MNT" --revision "$REVISION" > "$ROOT/raw/mount-$LABEL-t$i.log" 2>&1
  fi
  echo "mount $LABEL trial $i exit $?"
  sleep 2
  curl -s http://127.0.0.1:9100/metrics > "$ROOT/raw/metrics-$LABEL-t$i-before.txt" 2>/dev/null || true
  timeout 900 python3 "$ROOT/harness.py" probe --mount "$MNT" --max-files "$MAX_FILES" --ranges-per-kind 3 --range-mb "$RANGE_MB" --out "$ROOT/raw/probe-$LABEL-t$i.json" > "$ROOT/raw/probe-$LABEL-t$i.log" 2>&1
  echo "probe $LABEL trial $i exit $?"
  curl -s http://127.0.0.1:9100/metrics > "$ROOT/raw/metrics-$LABEL-t$i-after.txt" 2>/dev/null || true
  CACHE_USED=$(du -sb "$CACHE" | awk '{print $1}')
  FREE_AFTER=$(df -B1 /content | awk 'NR==2{print $4}')
  echo "{\"label\":\"$LABEL\",\"trial\":$i,\"backend\":\"$BACKEND\",\"cache_bytes_configured\":$CACHE_BYTES,\"cache_used_bytes\":$CACHE_USED,\"free_before\":$FREE_BEFORE,\"free_after\":$FREE_AFTER}" > "$ROOT/raw/meta-$LABEL-t$i.json"
  hf-mount stop "$MNT" >/dev/null 2>&1 || true
  sleep 1
done
cat "$ROOT"/raw/meta-$LABEL-t*.json
