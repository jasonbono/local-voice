#!/bin/bash
# Publishes a Hark release to GitHub, which is what install.sh installs.
#
#   scripts/release.sh 0.2.0        (or: make release VERSION=0.2.0)
#
# Bumps the version in the app and daemon, commits and tags it, builds
# Hark.app and the harkd wheel, and uploads them to a GitHub Release with
# the pinned requirements the installer uses. Needs: gh (signed in), uv,
# Xcode Command Line Tools.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

VERSION="${1:-}"
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "usage: $0 X.Y.Z" >&2; exit 1; }
TAG="v$VERSION"
OUT="$ROOT/dist/release"

[ -z "$(git status --porcelain)" ] || { echo "✗ Commit or stash your changes first." >&2; exit 1; }
git rev-parse -q --verify "refs/tags/$TAG" >/dev/null && { echo "✗ $TAG already exists." >&2; exit 1; }
# Users' Accessibility grants are tied to this certificate. A release signed
# any other way (build-app.sh falls back to ad-hoc) would silently stop Hark
# reading selections for everyone who updates.
security find-certificate -c "${HARK_SIGN_IDENTITY:-Hark Local Signing}" >/dev/null 2>&1 \
  || { echo "✗ The '${HARK_SIGN_IDENTITY:-Hark Local Signing}' signing certificate isn't in this Mac's keychain." >&2; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "✗ Sign in to GitHub first: gh auth login" >&2; exit 1; }

echo "▸ setting version $VERSION"
PLIST="app/Resources/Info.plist"
build_no="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$PLIST")"
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $VERSION" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion $((build_no + 1))" "$PLIST"
sed -i '' -E "s/^version = \".*\"/version = \"$VERSION\"/" daemon/pyproject.toml
(cd daemon && uv lock --quiet)

echo "▸ building"
rm -rf "$OUT" && mkdir -p "$OUT"
./scripts/build-app.sh
ditto -c -k --keepParent dist/Hark.app "$OUT/Hark.zip"
(cd daemon && uv build --wheel --quiet -o "$OUT")
(cd daemon && uv export --frozen --no-dev --no-emit-project --quiet -o "$OUT/harkd-requirements.txt")
ls "$OUT/harkd-$VERSION-py3-none-any.whl" >/dev/null

echo "▸ committing and tagging $TAG"
git add "$PLIST" daemon/pyproject.toml daemon/uv.lock
git commit --quiet -m "Release $TAG"
git tag -a "$TAG" -m "Hark $VERSION"
git push --quiet origin HEAD "$TAG"

echo "▸ publishing the GitHub release"
gh release create "$TAG" --title "Hark $VERSION" --generate-notes \
  "$OUT/Hark.zip" "$OUT/harkd-$VERSION-py3-none-any.whl" "$OUT/harkd-requirements.txt"

echo "✓ Released $TAG. Anyone can now install or update with:"
echo "  curl -fsSL https://raw.githubusercontent.com/jasonbono/local-voice/main/install.sh | bash"
