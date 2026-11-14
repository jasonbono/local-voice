# Hark

**Select text anywhere on your Mac. Press ⌥⎋. Listen.**

Hark is what macOS "Speak Selection" should be: a neural voice as good as the
subscription readers, running **100% locally** on Apple Silicon. No account, no
cloud, no per-character billing. Your text never leaves your machine.

- **Fast** — ~0.5 s from hotkey to first word, synthesized 10–14× faster than
  realtime on an M4 (Kokoro-82M on MLX).
- **Good** — 11 curated voices (US/UK, male/female). Pitch-preserving speed
  control from 0.8× to 3×.
- **Everywhere** — works in Safari, Mail, PDFs, Slack, VS Code, anything.
  Native Accessibility capture with an invisible clipboard fallback for
  Electron holdouts.
- **Considerate** — reads markdown, URLs, emails, bullet lists, shortcuts
  (⌘⇧Y, Cmd+Shift+P), menu paths (Settings → Keyboard) and numbers with
  units (~2 s, 494 ms) the way a human would, not the way a terminal would.

## How it works

```
┌─────────────┐   ⌥⎋    ┌──────────────────┐  HTTP (localhost)  ┌────────────────┐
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

## Install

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

Then select any text, press **⌥⎋** (Option-Escape), and listen. Press it again
to stop. The hotkey, voice, and speed are configurable from the menubar icon.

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
