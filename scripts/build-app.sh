#!/bin/bash
# Builds Hark.app into dist/.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
DIST="$ROOT/dist"
APP="$DIST/Hark.app"

echo "▸ swift build (release)"
swift build -c release --package-path app

echo "▸ assembling $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp app/.build/release/Hark "$APP/Contents/MacOS/Hark"
cp app/Resources/Info.plist "$APP/Contents/Info.plist"

if [ ! -f "$DIST/AppIcon.icns" ]; then
  echo "▸ rendering icon"
  swift scripts/make-icon.swift "$DIST"
  iconutil -c icns "$DIST/AppIcon.iconset" -o "$DIST/AppIcon.icns"
  rm -rf "$DIST/AppIcon.iconset"
fi
cp "$DIST/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"

# Ad-hoc signatures change on every build, and macOS ties the Accessibility
# grant to the signature — so each rebuild silently revokes it. Signing with a
# stable identity (even self-signed) keeps the grant across rebuilds.
IDENTITY="${HARK_SIGN_IDENTITY:-Hark Local Signing}"
if security find-certificate -c "$IDENTITY" >/dev/null 2>&1; then
  echo "▸ codesign ($IDENTITY)"
  codesign --force --deep --sign "$IDENTITY" "$APP"
else
  echo "▸ codesign (ad-hoc — Accessibility must be re-granted after each rebuild;"
  echo "  create a '$IDENTITY' code-signing certificate to avoid this, see README)"
  codesign --force --deep --sign - "$APP"
fi

echo "✓ $APP"
