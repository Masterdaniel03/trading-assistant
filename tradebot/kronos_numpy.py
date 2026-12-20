"""Kronos forecasts in plain NumPy, for PCs where PyTorch cannot run.

This module re-implements the forward pass of Kronos (tradebot/kronos_vendor, the authors' PyTorch code)
in NumPy and loads the same published weights. Two reasons: Windows Smart App Control blocks some PyTorch
builds on this PC (2.16 is blocked, 2.15 loads today, and that can change), and the version below is
several times faster for this job (see the cache, below). Tests compare it with the authors' code
whenever PyTorch is installed: tokens equal, predictions within about 1e-5. It follows `auto_regressive_inference` and `KronosPredictor.predict_batch`
step by step:

1. Each stock's window of candles (open, high, low, close, volume, amount) is scaled by its own mean
   and standard deviation and clipped at +-5.
2. The tokenizer's encoder turns each candle into two 10-bit tokens (the sign of each of 20 numbers).
3. The model reads the tokens and samples the next candle's tokens, one day at a time, `pred_len` times
   (temperature, then nucleus/top-p sampling), for `samples` separate paths.
4. The tokenizer's decoder turns the tokens back into candles; the paths are averaged and unscaled.

One change in how, not what, is computed: the original runs the whole sequence through the model again
at every step. Every attention layer in Kronos only looks backwards (causal), so the earlier positions'
values never change; they are computed once and kept (a key/value cache). The cross-attention that
predicts the second token looks at every position, exactly as the original does at inference time.
This makes a forecast about ten times cheaper and gives the same numbers up to float rounding.

The random draws come from NumPy, not PyTorch, so a path is not the one PyTorch would draw with the
same seed; the distribution is the same. Where PyTorch is available, tests compare the two directly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CLIP = 5.0
EPS_NORM = 1e-5            # RMSNorm
EPS_SCALE = 1e-5           # the per-window scaling


def _weights(repo: str, revision: str) -> tuple[dict, dict]:
    import json

    from huggingface_hub import hf_hub_download
    from safetensors.numpy import load_file
    config = json.loads(open(hf_hub_download(repo, "config.json", revision=revision), encoding="utf-8").read())
    return config, load_file(hf_hub_download(repo, "model.safetensors", revision=revision))


# ---------------------------------------------------------------- building blocks

def linear(x, w, b=None):
    # As a 2-D product: NumPy's batched (3-D) matmul with a transposed weight skips the fast BLAS path.
    y = (x.reshape(-1, x.shape[-1]) @ w.T).reshape(*x.shape[:-1], w.shape[0])
    return y if b is None else y + b


def rmsnorm(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS_NORM) * w


def silu(x):
    return x * 0.5 * (1.0 + np.tanh(0.5 * x))      # x * sigmoid(x), without overflow for large |x|


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def rope(x, positions, inv_freq):
    """Rotary position embedding, as RotaryPositionalEmbedding: x is (batch, heads, length, head_dim)."""
    freqs = positions[:, None].astype(np.float32) * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos, sin = np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)
    half = x.shape[-1] // 2
    rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos + rotated * sin


class Stack:
    """A stack of TransformerBlocks (causal self-attention with RoPE, then a SwiGLU feed-forward),
    with a key/value cache so that new positions can be added without recomputing old ones."""

    def __init__(self, w: dict, prefix: str, layers: int, heads: int):
        self.w, self.prefix, self.layers, self.heads = w, prefix, layers, heads

    def new_cache(self, batch: int, length: int, d: int) -> dict:
        hd = d // self.heads
        return {"k": np.zeros((self.layers, batch, self.heads, length, hd), np.float32),
                "v": np.zeros((self.layers, batch, self.heads, length, hd), np.float32), "n": 0}

    def __call__(self, x: np.ndarray, cache: dict) -> np.ndarray:
        b, n, d = x.shape
        hd = d // self.heads
        start = cache["n"]
        positions = np.arange(start, start + n)
        # causal: the new position i (absolute start + i) sees keys 0 .. start + i
        mask = np.arange(start + n)[None, :] > positions[:, None]
        for i in range(self.layers):
            p = f"{self.prefix}{i}."
            h = rmsnorm(x, self.w[p + "norm1.weight"])
            q, k, v = (linear(h, self.w[f"{p}self_attn.{m}_proj.weight"], self.w[f"{p}self_attn.{m}_proj.bias"])
                       .reshape(b, n, self.heads, hd).transpose(0, 2, 1, 3) for m in "qkv")
            inv = self.w[p + "self_attn.rotary.inv_freq"]
            q, k = rope(q, positions, inv), rope(k, positions, inv)
            cache["k"][i, :, :, start:start + n] = k
            cache["v"][i, :, :, start:start + n] = v
            keys, values = cache["k"][i, :, :, :start + n], cache["v"][i, :, :, :start + n]
            scores = (q @ keys.transpose(0, 1, 3, 2)) / np.float32(np.sqrt(hd))
            scores = np.where(mask, np.float32(-np.inf), scores)
            att = (softmax(scores) @ values).transpose(0, 2, 1, 3).reshape(b, n, d)
            x = x + linear(att, self.w[p + "self_attn.out_proj.weight"], self.w[p + "self_attn.out_proj.bias"])
            h = rmsnorm(x, self.w[p + "norm2.weight"])
            ff = silu(linear(h, self.w[p + "ffn.w1.weight"])) * linear(h, self.w[p + "ffn.w3.weight"])
            x = x + linear(ff, self.w[p + "ffn.w2.weight"])
        cache["n"] = start + n
        return x

    @staticmethod
    def repeat(cache: dict, times: int) -> dict:
        """The cache for each sequence repeated `times` times, next to each other (a, a, b, b, ...)."""
        return {"k": np.repeat(cache["k"], times, axis=1), "v": np.repeat(cache["v"], times, axis=1),
                "n": cache["n"]}


# ---------------------------------------------------------------- the tokenizer

class Tokenizer:
    def __init__(self, config: dict, w: dict):
        self.w, self.s1, self.s2 = w, int(config["s1_bits"]), int(config["s2_bits"])
        heads = int(config["n_heads"])
        self.d = int(config["d_model"])
        self.encoder = Stack(w, "encoder.", int(config["n_enc_layers"]) - 1, heads)
        self.decoder = Stack(w, "decoder.", int(config["n_dec_layers"]) - 1, heads)

    def encode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(batch, length, 6) scaled candles -> two (batch, length) token arrays (KronosTokenizer.encode)."""
        z = linear(x, self.w["embed.weight"], self.w["embed.bias"])
        z = self.encoder(z, self.encoder.new_cache(x.shape[0], x.shape[1], self.d))
        z = linear(z, self.w["quant_embed.weight"], self.w["quant_embed.bias"])
        bits = (z > 0).astype(np.int64)          # BSQ: only the sign of each number is kept
        powers = 2 ** np.arange(self.s1, dtype=np.int64)
        return (bits[..., :self.s1] * powers).sum(-1), (bits[..., self.s1:] * 2 ** np.arange(self.s2)).sum(-1)

    def bits(self, s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
        """KronosTokenizer.indices_to_bits(half=True)."""
        mask = 2 ** np.arange((self.s1 + self.s2) // 2, dtype=np.int64)
        x = np.concatenate([(s1[..., None] & mask) != 0, (s2[..., None] & mask) != 0], axis=-1)
        return (x.astype(np.float32) * 2 - 1) / np.float32(np.sqrt(self.s1 + self.s2))

    def decode(self, s1: np.ndarray, s2: np.ndarray, cache: dict) -> np.ndarray:
        """Tokens -> scaled candles, continuing `cache` (KronosTokenizer.decode)."""
        z = linear(self.bits(s1, s2), self.w["post_quant_embed.weight"], self.w["post_quant_embed.bias"])
        z = self.decoder(z, cache)
        return linear(z, self.w["head.weight"], self.w["head.bias"])


# ---------------------------------------------------------------- the model

class Model:
    def __init__(self, config: dict, w: dict):
        self.w, self.d = w, int(config["d_model"])
        self.stack = Stack(w, "transformer.", int(config["n_layers"]), int(config["n_heads"]))
        self.cross_heads = 4                     # DependencyAwareLayer's default

    def embed(self, s1, s2, stamp):
        """HierarchicalEmbedding plus TemporalEmbedding. stamp: (..., 5) minute, hour, weekday, day, month."""
        w, scale = self.w, np.float32(np.sqrt(self.d))
        x = np.concatenate([w["embedding.emb_s1.weight"][s1] * scale, w["embedding.emb_s2.weight"][s2] * scale], -1)
        x = linear(x, w["embedding.fusion_proj.weight"], w["embedding.fusion_proj.bias"])
        for j, name in enumerate(("minute", "hour", "weekday", "day", "month")):
            x = x + w[f"time_emb.{name}_embed.weight"][stamp[..., j]]
        return x

    def step(self, s1, s2, stamp, cache: dict) -> np.ndarray:
        """Run new positions through the transformer; returns their context (after the final norm)."""
        x = self.stack(self.embed(s1, s2, stamp), cache)
        return rmsnorm(x, self.w["norm.weight"])

    def s1_logits(self, context_last):
        return linear(context_last, self.w["head.proj_s1.weight"], self.w["head.proj_s1.bias"])

    def s2_logits(self, keys, values, context_last, s1_ids):
        """Kronos.decode_s2 for the last position. The query is the sampled first token's embedding; it attends
        to every position's context (no causal mask at inference). Its rotary embedding is for a length-1
        query, i.e. position 0, which leaves both query and keys unrotated, as in the original."""
        w, p, b = self.w, "dep_layer.cross_attn.", s1_ids.shape[0]
        hd = self.d // self.cross_heads
        q = linear(w["embedding.emb_s1.weight"][s1_ids], w[p + "q_proj.weight"], w[p + "q_proj.bias"])
        q = q.reshape(b, 1, self.cross_heads, hd).transpose(0, 2, 1, 3)
        scores = (q @ keys.transpose(0, 1, 3, 2)) / np.float32(np.sqrt(hd))
        att = (softmax(scores) @ values).transpose(0, 2, 1, 3).reshape(b, 1, self.d)
        att = linear(att, w[p + "out_proj.weight"], w[p + "out_proj.bias"])[:, 0]
        x2 = rmsnorm(context_last + att, w["dep_layer.norm.weight"])
        return linear(x2, w["head.proj_s2.weight"], w["head.proj_s2.bias"])

    def cross_kv(self, context):
        """Keys and values of the cross-attention for each position's context: (batch, heads, length, hd)."""
        w, p = self.w, "dep_layer.cross_attn."
        b, n, _ = context.shape
        hd = self.d // self.cross_heads
        return tuple(linear(context, w[f"{p}{m}_proj.weight"], w[f"{p}{m}_proj.bias"])
                     .reshape(b, n, self.cross_heads, hd).transpose(0, 2, 1, 3) for m in "kv")


def sample(logits: np.ndarray, temperature: float, top_p: float, u: np.ndarray) -> np.ndarray:
    """sample_from_logits with top_k = 0: temperature, then keep the most likely tokens up to `top_p` of the
    probability (always the first one past the threshold too), then draw one token per row, using the
    uniform random number `u` given for that row."""
    logits = logits / np.float32(temperature)
    if top_p < 1.0:
        order = np.argsort(-logits, axis=-1, kind="stable")
        cumulative = np.cumsum(softmax(np.take_along_axis(logits, order, -1)), axis=-1)
        drop = cumulative > top_p
        drop[:, 1:] = drop[:, :-1].copy()
        drop[:, 0] = False
        removed = np.zeros_like(drop)
        np.put_along_axis(removed, order, drop, axis=-1)
        logits = np.where(removed, -np.inf, logits)
    probs = softmax(logits.astype(np.float64))
    u = np.asarray(u, dtype=np.float64).reshape(-1, 1)
    return np.minimum((np.cumsum(probs, axis=-1) < u).sum(axis=-1), probs.shape[-1] - 1)


# ---------------------------------------------------------------- forecasting

def time_features(days: pd.DatetimeIndex) -> np.ndarray:
    """calc_time_stamps: minute, hour, weekday, day of month, month."""
    return np.stack([days.minute, days.hour, days.day_of_week, days.day, days.month], -1).astype(np.int64)


@dataclass
class Kronos:
    tokenizer: Tokenizer
    model: Model

    @classmethod
    def load(cls, kc: dict) -> "Kronos":
        tc, tw = _weights(kc["tokenizer"], kc["tokenizer_revision"])
        mc, mw = _weights(kc["weights"], kc["weights_revision"])
        return cls(Tokenizer(tc, tw), Model(mc, mw))

    def forecast(self, windows: list[pd.DataFrame], pred_len: int, samples: int, temperature: float,
                 top_p: float, rngs: list[np.random.Generator]) -> np.ndarray:
        """The average sampled path of the next `pred_len` candles for each window, unscaled:
        (windows, pred_len, 6) with columns open, high, low, close, volume, amount. All windows must
        have the same length (as predict_batch requires). Each window draws its random numbers from its
        own generator in `rngs`, so its forecast does not depend on which other windows share the batch."""
        x = np.stack([np.column_stack([w[["open", "high", "low", "close", "volume"]].to_numpy(np.float32),
                                       (w["volume"] * w[["open", "high", "low", "close"]].mean(axis=1))
                                       .to_numpy(np.float32)]) for w in windows])
        mean, std = x.mean(axis=1, keepdims=True), x.std(axis=1, keepdims=True)
        scaled = np.clip((x - mean) / (std + EPS_SCALE), -CLIP, CLIP).astype(np.float32)
        b, n = scaled.shape[:2]
        past = np.stack([time_features(pd.DatetimeIndex(w.index)) for w in windows])
        future = np.stack([time_features(pd.bdate_range(w.index[-1] + pd.offsets.BDay(1), periods=pred_len))
                           for w in windows])
        total = n + pred_len

        # The history, once per stock.
        s1, s2 = self.tokenizer.encode(scaled)
        cache = self.model.stack.new_cache(b, total, self.model.d)
        context = self.model.step(s1, s2, past, cache)
        keys, values = self.model.cross_kv(context)
        dec_cache = self.tokenizer.decoder.new_cache(b, total, self.tokenizer.d)
        self.tokenizer.decode(s1, s2, dec_cache)

        # Then `samples` paths per stock, side by side.
        cache = Stack.repeat(cache, samples)
        dec_cache = Stack.repeat(dec_cache, samples)
        keys, values = np.repeat(keys, samples, 0), np.repeat(values, samples, 0)
        last = np.repeat(context[:, -1], samples, 0)
        stamps = np.repeat(future, samples, 0)
        new1 = np.zeros((b * samples, pred_len), np.int64)
        new2 = np.zeros((b * samples, pred_len), np.int64)
        def draws():          # rows are laid out a, a, ..., b, b, ...: `samples` rows per window
            return np.concatenate([r.random(samples) for r in rngs])

        for i in range(pred_len):
            t1 = sample(self.model.s1_logits(last), temperature, top_p, draws())
            t2 = sample(self.model.s2_logits(keys, values, last, t1), temperature, top_p, draws())
            new1[:, i], new2[:, i] = t1, t2
            if i + 1 < pred_len:        # the last token is never fed back, as in the original
                stamp = stamps[:, i:i + 1]
                ctx = self.model.step(t1[:, None], t2[:, None], stamp, cache)
                k, v = self.model.cross_kv(ctx)
                keys, values = np.concatenate([keys, k], 2), np.concatenate([values, v], 2)
                last = ctx[:, 0]
        paths = self.tokenizer.decode(new1, new2, dec_cache)            # (b * samples, pred_len, 6)
        paths = paths.reshape(b, samples, pred_len, 6).mean(axis=1)
        return paths * (std + EPS_SCALE) + mean
