#!/bin/bash
# Removes Hark: the app, the voice engine in ~/.hark, its logs and settings.
# The downloaded voice model (~350 MB, in ~/.cache/huggingface) is shared with
# other tools that use Hugging Face, so it's only removed with --all.
#
#   curl -fsSL https://raw.githubusercontent.com/jasonbono/local-voice/main/uninstall.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/jasonbono/local-voice/main/uninstall.sh | bash -s -- --all
set -euo pipefail

if pgrep -x Hark >/dev/null; then
  osascript -e 'quit app "Hark"' >/dev/null 2>&1 || true
  sleep 1
  pkill -x Hark 2>/dev/null || true
fi
pkill -f "$HOME/.hark/" 2>/dev/null || true

rm -rf /Applications/Hark.app "$HOME/.hark" "$HOME/Library/Logs/Hark"
defaults delete ai.lucor.hark >/dev/null 2>&1 || true
# Forget the Accessibility grant so a reinstall starts clean.
tccutil reset Accessibility ai.lucor.hark >/dev/null 2>&1 || true

if [ "${1:-}" = "--all" ]; then
  rm -rf "$HOME/.cache/huggingface/hub/models--mlx-community--Kokoro-82M-bf16"
  echo "✓ Hark and its voice model are removed."
else
  echo "✓ Hark is removed."
  echo "  (The voice model stays in ~/.cache/huggingface; add --all to remove it too.)"
fi
