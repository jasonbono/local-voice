# Hark — local neural text-to-speech for macOS
.PHONY: all daemon app install run-daemon clean

all: daemon app

daemon:
	cd daemon && uv sync

app:
	./scripts/build-app.sh

# Installs the daemon launcher where Hark.app looks for it,
# and copies the app to /Applications.
install: all
	mkdir -p $(HOME)/.hark/bin
	ln -sf $(CURDIR)/daemon/.venv/bin/harkd $(HOME)/.hark/bin/harkd
	rm -rf /Applications/Hark.app
	cp -R dist/Hark.app /Applications/Hark.app
	@echo ""
	@echo "✓ Installed. Launch with:  open /Applications/Hark.app"
	@echo "  Select text anywhere, press ⌥⎋ (Option-Escape), and listen."

run-daemon:
	daemon/.venv/bin/harkd --log-level info

clean:
	rm -rf dist app/.build
