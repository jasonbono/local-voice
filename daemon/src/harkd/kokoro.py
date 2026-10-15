"""Kokoro inference with whole-segment prosody and windowed decoding.

Kokoro is not autoregressive. A cheap front end (PL-BERT plus the duration,
pitch and energy predictors) plans a whole segment at once, then the
iSTFTNet decoder renders it to audio — ~94% of the cost. Streaming used to
cut the text into pieces and run all of Kokoro on each piece, so every piece
was planned as a complete utterance: a falling, sentence-final pitch and a
pause wherever the cut fell ("Many Windows keyboards have no." …). Here the
front end always sees the whole segment and only the decoder runs in time
windows, so first audio arrives as fast as a short piece's would, with the
intonation of the full sentence.

The decoder is local (its convolutions see ~0.3 s either side) except for
its 58 instance norms, which normalize each channel by its mean and variance
over the whole window. Given the same statistics, two windows with 16
frames of context render the audio between them identically; given each
their own, a short window comes out a dB or two brighter or darker than its
neighbor, and the cut between them is audible. So:

- a later window starts out with the statistics its predecessor ended
  with, holds them through the decoder's reach past the cut (so both render
  the audio at the cut alike), then glides over EASE_FRAMES to the pool of
  the segment's windows so far — which approaches the whole segment's
  statistics as the windows add up;
- the first window, too short for its own statistics to be steady, blends
  them with a per-voice prior (recorded once from a reference passage),
  weighted by its length;
- a segment decoded in one window uses its own statistics, exactly as
  Kokoro does.
The decoder is reimplemented here over mlx-audio's weights (its own forward
pass hides the norms). check() proves the two agree, so an mlx-audio upgrade
that changes the decoder is caught instead of silently changing the sound.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from functools import partial

import mlx.core as mx
import numpy as np

log = logging.getLogger("harkd.kokoro")

SAMPLE_RATE = 24_000
FRAME_RATE = 40                    # duration frames per second
FRAME_SAMPLES = SAMPLE_RATE // FRAME_RATE   # 600
HAR_PER_FRAME = 120                # harmonic-source STFT frames per duration frame
MAX_PHONEMES = 510                 # PL-BERT context minus BOS/EOS

# A first window's norm statistics are blended as own·n/(n+PRIOR_FRAMES) +
# prior·PRIOR_FRAMES/(n+PRIOR_FRAMES), n = its length in frames: a 2.4 s
# opener leans ~5:3 on the prior. Measured best for seams across voices.
PRIOR_FRAMES = 160
EASE_FRAMES = 40           # a window glides from inherited to own statistics over 1 s

_LEAKY_GEN = 0.1
_LEAKY_POST = 0.01


@dataclass
class Plan:
    """One Kokoro segment, planned whole: durations, pitch, energy and the
    text features the decoder renders, plus the harmonic excitation (drawn
    once, so every window sees the same random phases and noise)."""

    graphemes: str
    tokens: list[str]          # the phoneme for each input id; "" for BOS/EOS
    pred_dur: np.ndarray       # frames per input id
    asr: mx.array              # (1, 512, T) aligned text features
    F0: mx.array               # (1, 2T) pitch curve
    N: mx.array                # (1, 2T) energy curve
    style: mx.array            # (1, 128) decoder half of the voice style
    har: mx.array              # (1, 120T + 1, 22) excitation spectrum
    starts: np.ndarray = field(init=False)   # first frame of each input id

    def __post_init__(self) -> None:
        ends = np.cumsum(self.pred_dur)
        self.starts = ends - self.pred_dur

    @property
    def frames(self) -> int:
        return int(self.pred_dur.sum())

    def span(self, i: int) -> tuple[int, int]:
        return int(self.starts[i]), int(self.starts[i] + self.pred_dur[i])


Stats = list[tuple[mx.array, mx.array]]   # per-norm (mean, var), call order


@dataclass
class Pool:
    """Norm statistics of a segment's windows so far: per norm, (mean,
    E[x²]) over everything decoded, weighted by `frames`."""

    stats: Stats
    frames: float


class Kokoro:
    """Plans and renders Kokoro segments for an mlx-audio Kokoro model."""

    def __init__(self, model) -> None:
        self.model = model
        self._conv_t: dict[int, mx.array] = {}
        self._norm_i = 0
        self._prior: Stats | None = None
        self._alpha = 1.0
        self._record: Stats | None = None
        self._pool: Pool | None = None
        self._pool_out: Stats | None = None
        self._start: Stats | None = None
        self._carry: Stats | None = None
        self._n = 0
        self._ease_from = 0.0
        self._carry_at = 0.0
        from mlx_audio.tts.models.kokoro.istftnet import AdaIN1d

        self.norms = sum(isinstance(m, AdaIN1d) for _, m in model.decoder.named_modules())
        install_fast_lstm(model)
        try:
            _bake_weight_norm(model.decoder)
        except Exception as exc:  # unexpected layer layout (a quantized model?)
            log.warning("weight-norm baking failed (%s); recomputing kernels per call", exc)

    # -- planning ------------------------------------------------------------

    def plan(self, phonemes: str, pack: mx.array, speed: float, graphemes: str = "") -> Plan:
        """Run the front end over a whole segment. Mirrors mlx-audio's
        Model.__call__ up to the decoder, step for step."""
        m = self.model
        vocab = m.vocab
        if not 0 < len(phonemes) <= MAX_PHONEMES:     # the voice pack has 510 rows
            raise ValueError(f"segment of {len(phonemes)} phonemes; Kokoro takes 1-{MAX_PHONEMES}")
        tokens = [p for p in phonemes if vocab.get(p) is not None]
        ref_s = pack[len(phonemes) - 1]     # the voice pack is indexed by length
        ids = mx.array([[0, *(vocab[p] for p in tokens), 0]])
        n = ids.shape[-1]
        lengths = mx.array([n])
        mask = mx.zeros((1, n), dtype=mx.bool_)

        bert_dur, _ = m.bert(ids, attention_mask=(~mask).astype(mx.int32))
        d_en = m.bert_encoder(bert_dur).transpose(0, 2, 1)
        s = ref_s[:, 128:]
        d = m.predictor.text_encoder(d_en, s, lengths, mask)
        x, _ = m.predictor.lstm(d)
        duration = mx.sigmoid(m.predictor.duration_proj(x)).sum(axis=-1) / speed
        duration = mx.nan_to_num(duration, nan=1.0, posinf=100, neginf=1.0)
        pred_dur = np.array(mx.clip(mx.round(duration), 1, 100).astype(mx.int32)[0])

        # The one-hot alignment matmul in mlx-audio is a gather: each frame
        # copies its token's column.
        idx = mx.array(np.repeat(np.arange(n), pred_dur))
        en = mx.take(d.transpose(0, 2, 1), idx, axis=2)
        F0, N = m.predictor.F0Ntrain(en, s)
        t_en = m.text_encoder(ids, lengths, mask)
        asr = mx.take(t_en, idx, axis=2)
        har = self._excitation(F0)
        mx.eval(asr, F0, N, har)
        return Plan(graphemes, ["", *tokens, ""], pred_dur, asr, F0, N, ref_s[:, :128], har)

    def _excitation(self, F0: mx.array) -> mx.array:
        """The generator's harmonic source for the whole segment, as the STFT
        frames its noise convolutions read (Generator.__call__'s first lines)."""
        gen = self.model.decoder.generator
        f0 = gen.f0_upsamp(F0[:, None].transpose(0, 2, 1))
        har_source, _, _ = gen.m_source(f0)
        har_source = mx.squeeze(har_source.transpose(0, 2, 1), axis=1)
        spec, phase = gen.stft.transform(har_source)
        return mx.concatenate([spec, phase], axis=1).swapaxes(2, 1)

    # -- decoding ------------------------------------------------------------

    def decode(
        self,
        plan: Plan,
        lo: int,
        hi: int,
        prior: Stats | None = None,
        pool: Pool | None = None,
        pool_out: Stats | None = None,
        start: Stats | None = None,
        ease_from: float = 0.0,
        carry: Stats | None = None,
        carry_at: float = 0.0,
        record: Stats | None = None,
    ) -> np.ndarray:
        """Render frames [lo, hi) → samples [600·lo, 600·hi) of the segment.

        Norm statistics: the window's own, or with a `pool` of the segment's
        earlier windows, the frame-weighted pool of those and its own, or
        with a `prior` (and no pool), its own blended toward the prior by
        its length. Then:

        start     statistics in force up to window frame `ease_from`, gliding
                  to the ones above over EASE_FRAMES after it
        carry     collects the statistics in force at window frame
                  `carry_at` (the next window's `start`)
        pool_out  collects the pool including this window (the next one's
                  `pool`, with weight pool.frames + hi − lo)
        record    collects the statistics used (to build a prior)
        """
        n = hi - lo
        self._norm_i = 0
        self._n = n
        self._prior = prior if pool is None else None
        self._alpha = n / (n + PRIOR_FRAMES)
        self._pool = pool
        self._pool_out = pool_out
        self._record = record
        self._start, self._ease_from = start, ease_from
        self._carry, self._carry_at = carry, carry_at
        try:
            audio = self._decoder(
                plan.asr[:, :, lo:hi],
                plan.F0[:, 2 * lo:2 * hi],
                plan.N[:, 2 * lo:2 * hi],
                plan.style,
                plan.har[:, HAR_PER_FRAME * lo:HAR_PER_FRAME * hi + 1, :],
            )
            mx.eval(audio)
            for out in (carry, pool_out):
                if out:
                    mx.eval(out)
        finally:
            self._prior = self._pool = self._pool_out = None
            self._record = self._start = self._carry = None
        return np.array(audio, dtype=np.float32).reshape(-1)

    def _norm(self, x: mx.array, eps: float) -> mx.array:
        """InstanceNorm1d over time with the statistics decode() describes.
        Means and E[x²] are what get pooled or blended, so the variance is
        that of the combined distribution (never below zero)."""
        i = self._norm_i
        mean = mx.mean(x, axis=2, keepdims=True)
        ex2 = mx.var(x, axis=2, keepdims=True) + mean * mean
        if self._pool is not None:
            p_mean, p_ex2 = self._pool.stats[i]
            a = self._n / (self._n + self._pool.frames)
            mean, ex2 = a * mean + (1 - a) * p_mean, a * ex2 + (1 - a) * p_ex2
            if self._pool_out is not None:
                self._pool_out.append((mean, ex2))
        else:
            if self._pool_out is not None:
                self._pool_out.append((mean, ex2))     # the pool starts unblended
            if self._prior is not None and self._alpha < 1.0:
                p_mean, p_var = self._prior[i]
                a = self._alpha
                mean, ex2 = (a * mean + (1 - a) * p_mean,
                             a * ex2 + (1 - a) * (p_var + p_mean * p_mean))
        var = mx.maximum(ex2 - mean * mean, 0.0)
        if self._record is not None:
            self._record.append((mean, var))
        if self._start is None:
            y = (x - mean) / mx.sqrt(var + eps)
            if self._carry is not None:
                self._carry.append((mean, var))
        else:
            s_mean, s_var = self._start[i]
            t = x.shape[2]
            pos = (mx.arange(t, dtype=mx.float32) + 0.5) * (self._n / t)   # in frames
            w = mx.clip((pos - self._ease_from) / EASE_FRAMES, 0.0, 1.0).reshape(1, 1, t)
            y = _eased_norm(x, w, s_mean, s_var, mean, var, eps)
            if self._carry is not None:
                wc = min(max((self._carry_at - self._ease_from) / EASE_FRAMES, 0.0), 1.0)
                self._carry.append((s_mean + wc * (mean - s_mean), s_var + wc * (var - s_var)))
        self._norm_i += 1
        return y

    def _adain(self, ada, x: mx.array, s: mx.array) -> mx.array:
        h = mx.expand_dims(ada.fc(s), axis=2)
        gamma, beta = mx.split(h, 2, axis=1)
        return (1 + gamma) * self._norm(x, ada.norm.eps) + beta

    def _conv(self, conv, x: mx.array, op) -> mx.array:
        """ConvWeighted.__call__. A baked layer's kernel is its weight_v."""
        if conv.__dict__.get("_hark_baked"):
            w = conv.weight_v
        else:
            from mlx_audio.tts.models.kokoro.istftnet import weight_norm

            w = weight_norm(conv.weight_v, conv.weight_g, dim=0)
        if not (x.shape[-1] == w.shape[-1] or conv.groups > 1):
            if not conv.__dict__.get("_hark_baked"):
                w = w.T
            else:
                wt = self._conv_t.get(id(conv))
                if wt is None:
                    wt = self._conv_t[id(conv)] = mx.contiguous(w.T)
                w = wt
        y = op(x, w, stride=conv.stride, padding=conv.padding,
               dilation=conv.dilation, groups=conv.groups)
        if conv.bias is not None:
            y = y + conv.bias.reshape(1, 1, -1)
        return y

    def _resblk1d(self, blk, x: mx.array, s: mx.array) -> mx.array:
        """AdainResBlk1d (the decoder's encode/decode blocks)."""
        r = blk.actv(self._adain(blk.norm1, x, s))
        r = r.swapaxes(2, 1)
        if blk.upsample_type != "none":
            r = self._conv(blk.pool, r, mx.conv_transpose1d)[:, 1:, :]
        r = self._conv(blk.conv1, r, mx.conv1d).swapaxes(2, 1)
        r = blk.actv(self._adain(blk.norm2, r, s))
        r = self._conv(blk.conv2, r.swapaxes(2, 1), mx.conv1d).swapaxes(2, 1)

        sc = x
        if blk.upsample_type != "none":
            sc = blk.upsample.interpolate(sc.swapaxes(2, 1)).swapaxes(2, 1)
        if blk.learned_sc:
            sc = self._conv(blk.conv1x1, sc.swapaxes(2, 1), mx.conv1d).swapaxes(2, 1)
        return (r + sc) / math.sqrt(2)

    def _resblock1(self, blk, x: mx.array, s: mx.array) -> mx.array:
        """AdaINResBlock1 (the generator's blocks), Snake activations."""
        for c1, c2, n1, n2, a1, a2 in zip(
            blk.convs1, blk.convs2, blk.adain1, blk.adain2, blk.alpha1, blk.alpha2
        ):
            xt = self._adain(n1, x, s)
            xt = xt + (1 / a1) * (mx.sin(a1 * xt) ** 2)
            xt = self._conv(c1, xt.swapaxes(2, 1), mx.conv1d).swapaxes(2, 1)
            xt = self._adain(n2, xt, s)
            xt = xt + (1 / a2) * (mx.sin(a2 * xt) ** 2)
            xt = self._conv(c2, xt.swapaxes(2, 1), mx.conv1d).swapaxes(2, 1)
            x = xt + x
        return x

    def _decoder(self, asr, F0_curve, N, s, har) -> mx.array:
        """Decoder.__call__ + Generator.__call__, the excitation passed in."""
        dec = self.model.decoder
        F0 = self._conv(dec.F0_conv, F0_curve[:, None, :].swapaxes(2, 1), mx.conv1d).swapaxes(2, 1)
        N = self._conv(dec.N_conv, N[:, None, :].swapaxes(2, 1), mx.conv1d).swapaxes(2, 1)
        x = self._resblk1d(dec.encode, mx.concatenate([asr, F0, N], axis=1), s)
        asr_res = self._conv(dec.asr_res[0], asr.swapaxes(2, 1), mx.conv1d).swapaxes(2, 1)
        res = True
        for blk in dec.decode:
            if res:
                x = mx.concatenate([x, asr_res, F0, N], axis=1)
            x = self._resblk1d(blk, x, s)
            if blk.upsample_type != "none":
                res = False

        gen = dec.generator
        for i in range(gen.num_upsamples):
            x = _leaky(x, _LEAKY_GEN)
            src = gen.noise_convs[i](har).swapaxes(2, 1)     # plain nn.Conv1d
            src = self._resblock1(gen.noise_res[i], src, s)
            x = self._conv(gen.ups[i], x.swapaxes(2, 1), mx.conv_transpose1d).swapaxes(2, 1)
            if i == gen.num_upsamples - 1:
                x = mx.pad(x, ((0, 0), (0, 0), (1, 0)))
            x = x + src
            xs = None
            for j in range(gen.num_kernels):
                y = self._resblock1(gen.resblocks[i * gen.num_kernels + j], x, s)
                xs = y if xs is None else xs + y
            x = xs / gen.num_kernels
        x = _leaky(x, _LEAKY_POST)
        x = self._conv(gen.conv_post, x.swapaxes(2, 1), mx.conv1d).swapaxes(2, 1)
        half = gen.post_n_fft // 2 + 1
        spec = mx.exp(x[:, :half, :])
        phase = mx.sin(x[:, half:, :])
        return gen.stft.inverse(spec, phase)

    # -- priors and self-check -------------------------------------------------

    def record_prior(self, plan: Plan, window: int = PRIOR_FRAMES):
        """Record a prior: the norm statistics of `plan`, pooled over windows
        of `window` frames so the work comes in short steps. Yields None
        after each window, then the statistics as (mean, var) numpy pairs."""
        pool = None
        for lo in range(0, plan.frames, window):
            hi = min(plan.frames, lo + window)
            pool_out: Stats = []
            self.decode(plan, lo, hi, pool=pool, pool_out=pool_out)
            pool = Pool(pool_out, (pool.frames if pool else 0) + hi - lo)
            yield None
        yield [(np.array(m), np.array(mx.maximum(e2 - m * m, 0.0))) for m, e2 in pool.stats]

    def check(self, phonemes: str, pack: mx.array) -> float:
        """Max abs difference between plan() + decode() and mlx-audio's own
        Model.__call__ on the same phonemes and excitation (the fast LSTM is
        checked against mlx-audio's when installed). ~1e-6 when they agree."""
        mx.random.seed(0)
        ref = self.model(phonemes, pack[len(phonemes) - 1], 1.0)
        mx.random.seed(0)
        plan = self.plan(phonemes, pack, 1.0)
        mine = self.decode(plan, 0, plan.frames)
        ref = np.array(ref).reshape(-1)
        if ref.shape != mine.shape:
            return math.inf
        return float(np.max(np.abs(ref - mine)))


@partial(mx.compile, shapeless=True)
def _eased_norm(x, w, s_mean, s_var, mean, var, eps):
    """Instance norm whose statistics glide from (s_mean, s_var) to (mean,
    var) as w goes 0 → 1 along time — one fused kernel, so the per-sample
    statistics are never materialized."""
    return (x - (s_mean + w * (mean - s_mean))) * mx.rsqrt(s_var + w * (var - s_var) + eps)


def _leaky(x: mx.array, slope: float) -> mx.array:
    return mx.where(x > 0, x, x * slope)


def _bake_weight_norm(decoder) -> None:
    """Fold each ConvWeighted's weight normalization into its weights:
    v <- g*v/|v|, g <- |v|. mlx-audio recomputes g*v/|v| on every call and
    gets the same kernel back (to rounding); _conv uses v as is, skipping
    ~7% of decode time without keeping a second copy of the weights."""
    from mlx_audio.tts.models.kokoro.istftnet import ConvWeighted, weight_norm

    for _, m in decoder.named_modules():
        if isinstance(m, ConvWeighted) and not getattr(m, "_hark_baked", False):
            w = weight_norm(m.weight_v, m.weight_g, dim=0)
            m.weight_v = w
            m.weight_g = mx.sqrt(mx.sum(w * w, axis=tuple(range(1, w.ndim)), keepdims=True))
            mx.eval(m.weight_v, m.weight_g)
            m.__dict__["_hark_baked"] = True


# -- fast LSTM --------------------------------------------------------------------
#
# mlx-audio's bidirectional LSTM steps through time in Python, ~10 MLX ops per
# step per direction, and the front end runs six of them (one over every
# frame of audio): ~150 ms for a 10 s sentence, more than the rest of the
# front end combined. This kernel runs a whole sequence in one launch — one
# threadgroup per direction, one thread per gate row, the hidden state in
# threadgroup memory — ~5× faster. Kokoro's LSTMs have 256 hidden units, so
# a direction's 1024 gate rows fill one threadgroup exactly.

_LSTM_SOURCE = r"""
    uint g = thread_position_in_threadgroup.x;      // gate row
    uint dir = threadgroup_position_in_grid.y;      // 0 forward, 1 backward
    const int L = xp_shape[1];
    const uint H4 = 4 * H;
    threadgroup float h_sh[H];
    threadgroup float gates[4 * H];
    float c = 0.0f;
    if (g < H) h_sh[g] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* W = WhT + dir * H4 * H + g;   // column g of Wh^T
    for (int s = 0; s < L; ++s) {
        int t = dir == 0 ? s : L - 1 - s;
        float acc = xp[(dir * L + t) * H4 + g];
        for (uint k = 0; k < H; ++k) acc += W[k * H4] * h_sh[k];
        gates[g] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g < H) {
            float i = 1.0f / (1.0f + metal::exp(-gates[g]));
            float f = 1.0f / (1.0f + metal::exp(-gates[H + g]));
            float gg = metal::precise::tanh(gates[2 * H + g]);
            float o = 1.0f / (1.0f + metal::exp(-gates[3 * H + g]));
            c = f * c + i * gg;
            float h = o * metal::precise::tanh(c);
            h_sh[g] = h;
            out[t * 2 * H + dir * H + g] = h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""
_lstm_kernel = None


def _fast_lstm_call(self, x, *_args, **_kwargs):
    """Drop-in for mlx-audio's LSTM.__call__ (the outputs Kokoro uses)."""
    global _lstm_kernel
    if _lstm_kernel is None:
        _lstm_kernel = mx.fast.metal_kernel(
            name="hark_bilstm", input_names=["xp", "WhT"], output_names=["out"],
            source=_LSTM_SOURCE,
        )
    if x.ndim == 2:
        x = x[None]
    cache = self.__dict__.get("_hark_whT")
    if cache is None:
        cache = mx.stack([self.Wh_forward.T, self.Wh_backward.T]).astype(mx.float32)
        mx.eval(cache)
        self.__dict__["_hark_whT"] = cache
    xp = mx.stack([
        mx.addmm(self.bias_ih_forward + self.bias_hh_forward, x[0], self.Wx_forward.T),
        mx.addmm(self.bias_ih_backward + self.bias_hh_backward, x[0], self.Wx_backward.T),
    ]).astype(mx.float32)
    H = self.hidden_size
    L = x.shape[1]
    (out,) = _lstm_kernel(
        inputs=[xp, cache], template=[("H", H)], grid=(4 * H, 2, 1),
        threadgroup=(4 * H, 1, 1), output_shapes=[(L, 2 * H)], output_dtypes=[mx.float32],
    )
    return out[None], None


def install_fast_lstm(model) -> bool:
    """Swap every LSTM in the model for the Metal one, after checking it
    agrees with mlx-audio's on random input. Returns whether it's in use."""
    from mlx_audio.tts.models.kokoro.modules import LSTM

    lstms = [m for _, m in model.named_modules() if isinstance(m, LSTM)]
    if not lstms or any(l.hidden_size != 256 or l.bias_ih_forward is None for l in lstms):
        log.warning("unexpected LSTM shapes; keeping mlx-audio's LSTM")
        return False
    try:
        probe = lstms[0]
        x = mx.random.normal((1, 37, probe.Wx_forward.shape[1]), key=mx.random.key(0))
        ref, _ = LSTM.__call__(probe, x)
        fast, _ = _fast_lstm_call(probe, x)
        err = float(mx.max(mx.abs(ref - fast)))
    except Exception as exc:  # no Metal, kernel compile error, API drift
        log.warning("fast LSTM unavailable (%s); keeping mlx-audio's", exc)
        return False
    if not err < 1e-4:
        log.warning("fast LSTM disagrees with mlx-audio's (max diff %.2g); not using it", err)
        return False
    fast_cls = type("HarkLSTM", (LSTM,), {"__call__": _fast_lstm_call})
    for l in lstms:
        l.__class__ = fast_cls
    log.info("fast LSTM in use (%d layers, max diff %.1g)", len(lstms), err)
    return True
