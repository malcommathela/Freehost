#!/usr/bin/env bash
set -u
EXP_ROOT="${1:-/content/exp14}"
MOUNT_ROOT="${2:-/content/exp14/mnt-glm52}"
for m in "$MOUNT_ROOT" /content/exp14/mnt-gpt2 /content/exp14/mnt-glm52; do
  if [ -n "${HFMOUNT_BIN:-}" ] && [ -x "${HFMOUNT_BIN:-}" ]; then
    "$HFMOUNT_BIN" stop "$m" 2>/dev/null || true
  fi
  fusermount -u "$m" 2>/dev/null || true
  umount "$m" 2>/dev/null || true
done
pkill -f hf-mount 2>/dev/null || true
pkill -f '/colibri ' 2>/dev/null || true
sleep 2
rm -rf "$EXP_ROOT/hf-cache" "$EXP_ROOT/hf-cache-nocache" "$EXP_ROOT/mnt-gpt2" "$EXP_ROOT/mnt-glm52" "$EXP_ROOT/colibri-probe" "$EXP_ROOT/.cache-synthetic"
echo "cleanup done; remaining:"
df -h /content 2>/dev/null || df -h /
ps aux | grep -E 'hf-mount|colibri' | grep -v grep || echo "no experiment processes remain"
