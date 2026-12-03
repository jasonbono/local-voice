#!/bin/bash
# Hark installer: local neural text-to-speech for macOS.
#
#   curl -fsSL https://raw.githubusercontent.com/jasonbono/local-voice/main/install.sh | bash
#
# Installs the newest release, or updates an existing install (run it again).
# Everything except the app itself lives in ~/.hark, so nothing else on the
# Mac is touched: no Homebrew, no Xcode, no system Python, no shell config.
#
#   ~/.hark/uv        a private copy of uv (installs Python and packages)
#   ~/.hark/python    the Python it installs
#   ~/.hark/venv      the voice engine (harkd)
#   ~/.hark/bin/harkd what Hark.app launches
#   /Applications/Hark.app
#
# Uninstall: curl -fsSL https://raw.githubusercontent.com/jasonbono/local-voice/main/uninstall.sh | bash
set -euo pipefail
# Everything runs from main(), called on the last line: if the download is
# cut off partway, bash never runs a half-read script.
main() {

REPO="${HARK_REPO:-jasonbono/local-voice}"
HARK_HOME="$HOME/.hark"
APP_DIR="${HARK_APP_DIR:-/Applications}"
PYTHON_VERSION="3.12"
MODEL_REPO="mlx-community/Kokoro-82M-bf16"

bold=$'\033[1m'; dim=$'\033[2m'; red=$'\033[31m'; green=$'\033[32m'; reset=$'\033[0m'
step() { printf '\n%s▸ %s%s\n' "$bold" "$1" "$reset"; }
note() { printf '  %s%s%s\n' "$dim" "$1" "$reset"; }
die()  { printf '\n%s✗ %s%s\n' "$red" "$1" "$reset" >&2; exit 1; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# ── Check this Mac ──────────────────────────────────────────────────────────
step "Checking this Mac"
[ "$(uname -s)" = "Darwin" ] || die "Hark only runs on macOS."
[ "$(uname -m)" = "arm64" ] || die "Hark needs an Apple Silicon Mac (M1 or newer). This one has an Intel chip."
macos_major="$(sw_vers -productVersion | cut -d. -f1)"
[ "$macos_major" -ge 14 ] || die "Hark needs macOS 14 (Sonoma) or newer. This Mac has $(sw_vers -productVersion)."
[ -w "$APP_DIR" ] || die "Can't write to $APP_DIR. Run this from an administrator account."
note "Apple Silicon, macOS $(sw_vers -productVersion)"

# ── Find the newest release ─────────────────────────────────────────────────
step "Finding the newest version of Hark"
if [ -n "${HARK_RELEASE_DIR:-}" ]; then  # testing: install from a local dist/release
  whl="$(ls "$HARK_RELEASE_DIR"/harkd-*-py3-none-any.whl | head -1)"
  VERSION="$(basename "$whl" | cut -d- -f2)"; TAG="v$VERSION"; DL="file://$HARK_RELEASE_DIR"
else
# /releases/latest redirects to /releases/tag/<tag>: no API token needed.
latest_url="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest")" \
  || die "Couldn't reach GitHub. Check the internet connection and try again."
TAG="${latest_url##*/}"
case "$TAG" in v*) ;; *) die "No Hark release found on github.com/$REPO." ;; esac
VERSION="${TAG#v}"
DL="https://github.com/$REPO/releases/download/$TAG"
fi
note "Hark $VERSION"

fetch() {  # fetch <url> <dest>
  curl -fL --progress-bar --retry 3 -o "$2" "$1" || die "Download failed: $1"
}

# ── uv (private copy) ───────────────────────────────────────────────────────
step "Setting up Python (private to Hark)"
mkdir -p "$HARK_HOME/bin"
export UV_PYTHON_INSTALL_DIR="$HARK_HOME/python"
export UV_CACHE_DIR="$TMP/uv-cache"
export UV_NO_CONFIG=1
# Always use the Python uv installs into ~/.hark, never one already on the
# Mac (Homebrew's, say): removing or upgrading that would break Hark.
export UV_PYTHON_PREFERENCE=only-managed
if [ ! -x "$HARK_HOME/uv/uv" ]; then
  curl -fsSL https://astral.sh/uv/install.sh \
    | env UV_INSTALL_DIR="$HARK_HOME/uv" UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1 \
    || die "Couldn't install uv (the Python installer)."
fi
UV="$HARK_HOME/uv/uv"
"$UV" python install "$PYTHON_VERSION" --quiet || die "Couldn't install Python $PYTHON_VERSION."
note "Python $PYTHON_VERSION"

# ── Voice engine ────────────────────────────────────────────────────────────
step "Installing the voice engine (about 1 GB, a few minutes)"
WHEEL="harkd-$VERSION-py3-none-any.whl"
fetch "$DL/$WHEEL" "$TMP/$WHEEL"
fetch "$DL/harkd-requirements.txt" "$TMP/requirements.txt"
# Build into a fresh venv and swap it in, so a failed update leaves the
# working install alone.
NEW_VENV="$HARK_HOME/venv.new"
rm -rf "$NEW_VENV"
"$UV" venv "$NEW_VENV" --python "$PYTHON_VERSION" --relocatable --quiet
"$UV" pip install --python "$NEW_VENV/bin/python" --quiet \
  -r "$TMP/requirements.txt" || die "Couldn't install the voice engine's packages."
"$UV" pip install --python "$NEW_VENV/bin/python" --quiet --no-deps "$TMP/$WHEEL" \
  || die "Couldn't install the voice engine."

# Stop a running Hark and engine before swapping them out.
if [ "$APP_DIR" = /Applications ] && pgrep -x Hark >/dev/null; then
  osascript -e 'quit app "Hark"' >/dev/null 2>&1 || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do pgrep -x Hark >/dev/null || break; sleep 0.5; done
  pkill -x Hark 2>/dev/null || true
fi
# The engine runs as ".hark/venv/bin/python .hark/bin/harkd …", so match
# either path.
pkill -f "$HARK_HOME/(venv|bin)/" 2>/dev/null || true

rm -rf "$HARK_HOME/venv"
mv "$NEW_VENV" "$HARK_HOME/venv"   # --relocatable: its scripts survive the move
ln -sfn "$HARK_HOME/venv/bin/harkd" "$HARK_HOME/bin/harkd"
note "harkd $VERSION"

# ── Voice model ─────────────────────────────────────────────────────────────
step "Downloading the voice model (about 350 MB, one time)"
HF_HUB_VERBOSITY=error "$HARK_HOME/venv/bin/python" - "$MODEL_REPO" <<'PY' || die "Couldn't download the voice model."
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1])
PY

# ── The app ─────────────────────────────────────────────────────────────────
step "Installing Hark.app"
fetch "$DL/Hark.zip" "$TMP/Hark.zip"
mkdir -p "$TMP/app"
ditto -x -k "$TMP/Hark.zip" "$TMP/app"
[ -d "$TMP/app/Hark.app" ] || die "The download didn't contain Hark.app."
rm -rf "$APP_DIR/Hark.app"
mv "$TMP/app/Hark.app" "$APP_DIR/Hark.app"
# curl doesn't quarantine downloads, but a browser-downloaded copy would be.
xattr -dr com.apple.quarantine "$APP_DIR/Hark.app" 2>/dev/null || true
note "$APP_DIR/Hark.app"

# ── Done ────────────────────────────────────────────────────────────────────
[ -n "${HARK_NO_OPEN:-}" ] || open "$APP_DIR/Hark.app"
cat <<EOF

${green}${bold}✓ Hark $VERSION is installed.${reset}

  Hark is opening now. It lives in the menu bar (top right of the screen).

  One last step: macOS will ask you to let Hark use ${bold}Accessibility${reset}, so
  it can read the text you select. Turn on the switch next to Hark in
  System Settings → Privacy & Security → Accessibility.

  Then select any text, hold the ${bold}right Option${reset} key (⌥) and press the
  ${bold}right Command${reset} key (⌘). Hark reads it aloud. Do it again to stop.

  To update later, run the same command again.
EOF
}

main "$@"
