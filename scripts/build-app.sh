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

echo "▸ codesign (ad-hoc)"
codesign --force --deep --sign - "$APP"

echo "✓ $APP"
