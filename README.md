# Hark

**Hark reads aloud whatever you're reading, the moment you ask.**

Select some text on your Mac, press the hotkey, and a natural voice reads it to
you. It works in web pages, email, PDFs, documents, chat, anywhere.

Hark is made for people with dyslexia, and for anyone who'd rather listen than
squint at a wall of text. It's free.

- **Instant.** About half a second from key press to the first word.
- **Sounds good.** A modern neural voice, not the robot voice built into
  macOS. 11 voices to choose from, and you can speed it up or slow it down.
- **Private.** Everything runs on your own Mac. Your text never goes to the
  internet, and there's no account or subscription.
- **Reads things properly.** Links, email addresses, bullet points, numbers
  and units are read the way a person would say them.

## Install

You need a Mac with an Apple chip (M1 or newer) and macOS 14 or newer.

1. Open **Terminal** (press ⌘ Space, type *Terminal*, press Return).
2. Paste this line and press Return:

   ```sh
   curl -fsSL https://raw.githubusercontent.com/jasonbono/local-voice/main/install.sh | bash
   ```

3. Wait a few minutes while it downloads the voice (about 1.5 GB in total).
   Hark opens by itself when it's done.
4. Hark asks for **Accessibility** access so it can read the text you select.
   Click the button, then turn on the switch next to **Hark** in System
   Settings.

## Use it

1. Select some text.
2. Hold the **right Option** key (⌥) and press the **right Command** key (⌘).
3. Listen. Do it again to stop.

A small panel shows what's being read, with pause, skip and speed buttons.
Click the Hark icon in the menu bar (top right of the screen) to change the
voice, the speed, or the hotkey, or to start Hark when your Mac starts.

**Update:** run the same install line again.

**Uninstall:**

```sh
curl -fsSL https://raw.githubusercontent.com/jasonbono/local-voice/main/uninstall.sh | bash
```

---

*The rest of this page is for developers.*

## How it works

```
┌─────────────┐ hotkey  ┌──────────────────┐  HTTP (localhost)  ┌────────────────┐
│  any app     │ ──────▶ │  Hark.app         │ ─────────────────▶ │  harkd          │
│  (selection) │         │  Swift menubar    │ ◀───────────────── │  Python daemon  │
└─────────────┘         │  AVAudioEngine    │   streamed PCM     │  Kokoro on MLX  │
                        │  floating HUD     │   sentence frames  └────────────────┘
                        └──────────────────┘
```

- **`daemon/`** — `harkd`, a FastAPI server bound to `127.0.0.1:8787`. Loads
  [Kokoro-82M](https://huggingface.co/mlx-community/Kokoro-82M-bf16)
  (Apache-2.0) via [mlx-audio](https://github.com/Blaizzy/mlx-audio), normalizes
  text, splits it into sentences, and streams float32 PCM. Kokoro plans each
  sentence's intonation whole, then its audio is decoded in windows — a short
  first one for fast first audio — so a sentence is never cut short.
- **`app/`** — a native Swift menubar app. Global hotkey via Carbon, selection
  capture via the Accessibility API (with a save-and-restore clipboard fallback),
  gapless streaming playback through `AVAudioUnitTimePitch`, and a floating
  glass HUD with per-sentence progress, pause, skip, and speed.

## Building from source

Requires: Apple Silicon Mac, macOS 14+, [uv](https://docs.astral.sh/uv/),
Xcode Command Line Tools.

```sh
make install        # builds daemon + app, installs to /Applications
open /Applications/Hark.app
```

First launch walks you through the two one-time steps:

1. **Voice engine** — the model (~350 MB) downloads from Hugging Face on first
   run, then everything is offline.
2. **Accessibility access** — required to read your selection. System Settings
   → Privacy & Security → Accessibility → enable Hark.

**Rebuilding often?** By default the app is ad-hoc signed, which changes on
every build and makes macOS revoke the Accessibility grant. Create a stable
signing identity once — Keychain Access → Certificate Assistant → Create a
Certificate…, name **Hark Local Signing**, Identity Type *Self Signed Root*,
Certificate Type *Code Signing* — and `make install` will sign with it
(override the name with `HARK_SIGN_IDENTITY`).

## Releasing

`make release VERSION=0.2.0` bumps the version, tags it, builds Hark.app and
the `harkd` wheel, and publishes a GitHub Release. `install.sh` always installs
the newest release: it puts a private uv, Python and `harkd` venv in `~/.hark`,
downloads the model, and moves Hark.app to `/Applications`. Because `curl`
doesn't quarantine what it downloads, Gatekeeper doesn't block the unnotarized
app. To try a release before publishing it, build `dist/release` and run
`HARK_RELEASE_DIR=$PWD/dist/release ./install.sh`.

Release builds are signed the same way as `make install`. With the **Hark
Local Signing** certificate, an update keeps a user's Accessibility grant.
Ad-hoc signed releases make each user grant it again after every update.

## The daemon is a product API too

`harkd` speaks a simple OpenAI-ish HTTP API, so anything can use it:

```sh
# One-shot WAV
curl -s localhost:8787/wav -H 'Content-Type: application/json' \
  -d '{"text": "It works from curl too.", "voice": "bm_fable"}' > out.wav

# Streaming frames (HKM1 = JSON meta, HKA1 = float32 PCM @ 24 kHz)
curl -s localhost:8787/speak -d '{"text": "..."}' --output -

# Catalog
curl -s localhost:8787/voices
```

## Development

```sh
make daemon                 # uv sync
make run-daemon             # run harkd in the foreground
make app                    # build dist/Hark.app
cd daemon && uv run pytest  # daemon tests
```

Logs: `~/Library/Logs/Hark/harkd.log`.

## License notes

Kokoro-82M weights are Apache-2.0 and were trained on permissive/non-copyrighted
audio — the cleanest possible base for redistribution or a commercial product.
mlx-audio is MIT. Nothing in this stack is encumbered.
