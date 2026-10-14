"""Manual A/B listening for text-normalization changes.

Renders each sample twice through Hark's exact synthesis path
(normalize -> chunk -> Engine.pieces, with the chunk pauses):

  before  textnorm + chunker as of a git ref (default: main), loaded from
          `git show` into a temporary package, so the working tree is untouched
  after   the harkd in this checkout

and writes OUTDIR/<sample>__<voice>__{before,after}.wav plus OUTDIR/index.md,
which lists both chunk sequences (text and pause) side by side so you can read
along while listening.

Samples are line-break corpus fixtures (tests/fixtures/linebreak_corpus.json,
by id) or the built-in SAMPLES below. With no sample names, every built-in
sample and the DEFAULT_FIXTURES are rendered.

Usage (from daemon/):
  uv run --frozen python scripts/ab_listen.py OUTDIR [SAMPLE ...]
      [--base REF] [--voices af_heart,am_michael] [--source] [--text-only]

  --base REF     git ref for "before" (default: main)
  --voices V,..  Kokoro voice ids (default: af_heart,am_michael)
  --source       pass each fixture's app bundle id (and each built-in sample's
                 source) to normalize() for "after" (the app sends it)
  --text-only    write index.md only; no model is loaded

Loads the Kokoro model in-process (a few seconds); the running harkd daemon is
not touched. Synthesis is seeded, so re-runs are comparable.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import subprocess
import sys
import tempfile
from pathlib import Path

DAEMON = Path(__file__).resolve().parents[1]
REPO = DAEMON.parent
PKG = "daemon/src/harkd"
CORPUS = DAEMON / "tests" / "fixtures" / "linebreak_corpus.json"

DEFAULT_FIXTURES = ["notes_ax_rct_design", "safari_headings_paras", "md_lists_mixed_indent",
                    "pdf_compound_vs_hyphenation", "word_ax_vertical_tab"]

# name -> (text, source bundle id or None)
SAMPLES = {
    "notes_two_paragraphs": (
        "RCT design\nTo cut down on latency, we will secure advance approval to publish the interim results within "
        "two weeks of each analysis\nTo keep the trial blinded, the statistician will hold the allocation key and "
        "release it only after the final database lock\nday 1: RR ×/÷ 9 (95% CL)\n"
        "day 30: RR ×/÷ 3 (95% CL)", "com.apple.Notes"),
    "mail_sentence_drag": (
        "The database cutover is now\nscheduled for Saturday, March 14 at 10 p.m. Eastern, and we expect the\n"
        "maintenance window to last about four hours.", "com.apple.mail"),
    "python_comment_block": (
        "# The FrameReader and FrameWriter classes share a single buffer\n# so that streaming callers never "
        "observe a partially written frame\n# at all. See tests/test_frames.py for an example of how this is\n"
        "# done.", "com.microsoft.VSCode"),
    "keynote_shift_return_title": (
        "Annual Report on the State of\x0bOn-Device Speech Synthesis\rPrepared for the board, October 2026",
        "com.apple.iWork.Keynote"),
}


def load_base_package(ref: str, into: Path):
    """Materialize harkd as of `ref` as the package "harkd_base"; return its
    (textnorm, chunker) modules."""
    names = subprocess.run(["git", "-C", str(REPO), "ls-tree", "--name-only", ref, PKG + "/"],
                           check=True, capture_output=True, text=True).stdout.split()
    pkg = into / "harkd_base"
    pkg.mkdir()
    for name in names:
        if name.endswith(".py"):
            src = subprocess.run(["git", "-C", str(REPO), "show", f"{ref}:{name}"],
                                 check=True, capture_output=True, text=True).stdout
            (pkg / Path(name).name).write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("harkd_base", pkg / "__init__.py",
                                                  submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["harkd_base"] = mod
    spec.loader.exec_module(mod)
    return importlib.import_module("harkd_base.textnorm"), importlib.import_module("harkd_base.chunker")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outdir", type=Path)
    ap.add_argument("samples", nargs="*")
    ap.add_argument("--base", default="main")
    ap.add_argument("--voices", default="af_heart,am_michael")
    ap.add_argument("--source", action="store_true")
    ap.add_argument("--text-only", action="store_true")
    args = ap.parse_args()

    fixtures = {f["id"]: f for f in json.loads(CORPUS.read_text(encoding="utf-8"))}
    inputs: dict[str, tuple[str, str | None, str]] = {}      # name -> (text, source, label)
    for name in args.samples or [*SAMPLES, *DEFAULT_FIXTURES]:
        if name in SAMPLES:
            text, src = SAMPLES[name]
            inputs[name] = (text, src, "built-in sample")
        elif name in fixtures:
            f = fixtures[name]
            inputs[name] = (f["raw"], f["app_bundle_id"], f["source"])
        else:
            ap.error(f"unknown sample {name!r} (not a built-in sample or corpus fixture id)")

    from harkd import chunker, textnorm

    args.outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        old_tn, old_ch = load_base_package(args.base, Path(tmp))
        engine = None
        if not args.text_only:
            import mlx.core as mx
            import numpy as np
            import soundfile as sf

            from harkd.engine import SAMPLE_RATE, Engine
            engine = Engine()
            engine.warmup()      # self-checks the windowed decoder

        md = [f"# Hark A/B: `{args.base}` (before) vs working tree (after)\n"]
        for name, (text, src, label) in inputs.items():
            src = src if args.source else None
            takes_source = "source" in inspect.signature(old_tn.normalize).parameters
            before = old_ch.chunk(old_tn.normalize(text, src) if takes_source else old_tn.normalize(text))
            after = chunker.chunk(textnorm.normalize(text, src))
            md.append(f"## {name} ({label}; source={src})\n\n```\n{text[:600]}\n```\n")
            for tag, chunks in (("before", before), ("after", after)):
                md.append(f"**{tag}**\n")
                md.extend(f"- `[{c.pause_ms:3d} ms]` {c.text}" for c in chunks)
                md.append("")
                if engine is None:
                    continue
                for voice in args.voices.split(","):
                    mx.random.seed(0)
                    with engine.lock:
                        parts = [pcm for _, pcm in engine.pieces(chunks, voice, 1.0)]
                    path = args.outdir / f"{name}__{voice}__{tag}.wav"
                    sf.write(path, np.concatenate(parts), SAMPLE_RATE)
                    print(path)
    index = args.outdir / "index.md"
    index.write_text("\n".join(md), encoding="utf-8")
    print(index)


if __name__ == "__main__":
    main()
