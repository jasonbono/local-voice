# Hark — local neural text-to-speech for macOS
.PHONY: all daemon app install release run-daemon clean

all: daemon app

daemon:
	cd daemon && uv sync

app:
	./scripts/build-app.sh

LSREGISTER = /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister

# Installs the daemon launcher where Hark.app looks for it, and moves the
# app to /Applications. Moved, not copied: a second Hark.app in dist/ gets
# picked up by Spotlight and Launch Services, so it can be the one that opens
# (or starts at login) without its own Accessibility grant.
install: all
	mkdir -p $(HOME)/.hark/bin
	ln -sf $(CURDIR)/daemon/.venv/bin/harkd $(HOME)/.hark/bin/harkd
	rm -rf /Applications/Hark.app
	mv dist/Hark.app /Applications/Hark.app
	$(LSREGISTER) -u $(CURDIR)/dist/Hark.app 2>/dev/null || true
	@echo ""
	@echo "✓ Installed. Launch with:  open /Applications/Hark.app"
	@echo "  Select text anywhere, hold right ⌥ and press right ⌘, and listen."

# Publishes a GitHub Release that install.sh installs: make release VERSION=0.2.0
release:
	./scripts/release.sh $(VERSION)

run-daemon:
	daemon/.venv/bin/harkd --log-level info

clean:
	rm -rf dist app/.build
