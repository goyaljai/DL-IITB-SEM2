"""Manual Prefix-Tuning (Li & Liang, 2021) for T5.

WHY THIS FILE EXISTS (instead of peft's PrefixTuningConfig):
  peft's T5 prefix path is broken for flan-t5-small — its config derivation
  miscounts the model's dimensions (it read num_attention_heads=8 where it
  needed the layer count), producing an embedding width that can never be
  reshaped into per-layer K/V ("shape [8,10,16,6,85] invalid for input of
  size 655360", then concat mismatches even with explicit config). After
  diagnosing through peft's PrefixEncoder source we implement the paper's
  mechanism directly. (Note: flan-t5-small has 8+8 blocks, not 6+6.)

THE MECHANISM (paper): each self-attention layer gets L "virtual tokens" —
  learned d_model vectors prepended to that layer's hidden states. The layer's
  own k/v projections turn them into prefix keys/values, so every real token
  attends to L extra learned positions. The frozen backbone is steered without
  updating it. Prefix positions are trimmed from the output, so downstream
  layers see the original sequence length.

THE SHAPE GOTCHAS this implementation had to solve (debugged live):
  1. T5 feeds a 4D mask (B, 1, q, kv) to encoder layers, not the (B, 1, 1, kv)
     shape we first assumed — extend BOTH q and kv dims or scores(266) meet
     mask(256) and explode.
  2. position_bias must be padded ONLY while still un-extended: block 0
     computes it on the extended sequence and hands it down; padding again
     breaks every later block.
  3. The decoder's causal mask is rebuilt manually: prefix queries attend to
     everything, real queries keep causality, prefix keys are visible to all.

  Trainable params: 16 stacks (8 enc + 8 dec) x L x d_model(512).
"""
import os
import torch
import torch.nn.functional as F

_DEBUG = os.environ.get("PREFIX_DEBUG") == "1"


def _dbg(tag, **shapes):
    if _DEBUG:
        print(f"[prefix:{tag}]", {k: (tuple(v.shape) if torch.is_tensor(v) else v)
                                  for k, v in shapes.items()})


class _Prefix(torch.nn.Module):
    def __init__(self, d_model, L):
        super().__init__()
        self.emb = torch.nn.Parameter(torch.randn(L, d_model) * 0.02)


def _wrap_enc_layer(layer, adapter, L):
    orig = layer.forward

    def wrapped(hidden_states, attention_mask=None, position_bias=None, **kw):
        B = hidden_states.size(0)
        px = adapter.emb.unsqueeze(0).expand(B, -1, -1)
        hidden = torch.cat([px, hidden_states], dim=1)
        if attention_mask is not None:
            # encoder mask arrives as (B, 1, q, kv): extend BOTH dims — prefix
            # queries and prefix keys are all attendable in bidirectional attention
            attention_mask = F.pad(attention_mask, (L, 0, L, 0), value=1)
        # pad the bias ONLY while it is still un-extended (block 0 returns it
        # already extended; padding twice breaks shapes)
        if position_bias is not None and position_bias.size(-1) == hidden_states.size(1):
            position_bias = F.pad(position_bias, (L, 0), value=0.0)
        _dbg("enc", hidden=hidden, mask=attention_mask, bias=position_bias)
        out = orig(hidden, attention_mask=attention_mask,
                   position_bias=position_bias, **kw)
        if isinstance(out, tuple):
            return (out[0][:, L:],) + out[1:]
        return out[:, L:]

    return wrapped


def _wrap_dec_self_layer(layer, adapter, L):
    orig = layer.forward

    def wrapped(hidden_states, attention_mask=None, position_bias=None, **kw):
        B = hidden_states.size(0)
        px = adapter.emb.unsqueeze(0).expand(B, -1, -1)
        hidden = torch.cat([px, hidden_states], dim=1)
        if attention_mask is not None:
            # decoder causal mask (B, 1, q, kv): rebuild as additive (0 / -inf)
            # extended: prefix queries attend to everything; real queries keep causality
            q, kv = hidden.size(1), hidden.size(1)
            neg = torch.finfo(attention_mask.dtype).min
            new_mask = torch.zeros(B, 1, q, kv, dtype=attention_mask.dtype,
                                   device=attention_mask.device)
            new_mask[:, :, L:, L:] = attention_mask  # original causal block
            # prefix rows and prefix columns stay 0 (fully attendable)
            attention_mask = new_mask
        if position_bias is not None and position_bias.size(-1) == hidden_states.size(1):
            position_bias = F.pad(position_bias, (L, 0), value=0.0)
        _dbg("dec", hidden=hidden, mask=attention_mask, bias=position_bias)
        out = orig(hidden, attention_mask=attention_mask,
                   position_bias=position_bias, **kw)
        if isinstance(out, tuple):
            return (out[0][:, L:],) + out[1:]
        return out[:, L:]

    return wrapped


def attach_prefix(model, L):
    """Attach prefix adapters to all self-attention layers; freeze the backbone.
    Returns the number of stacks patched (12 for T5-small)."""
    # Prefix-tuning and KV-caching are incompatible: with use_cache=True,
    # generate() feeds the decoder ONE token per step — the wrapper would
    # prepend the prefix every step (corrupting the cache), and the causal-mask
    # rebuild in _wrap_dec_self_layer assumes q_len == kv_len and crashes
    # (found 2026-12-15 via the Mac diagnostic: mask (B,1,1,102) vs (B,1,102,102)).
    # Kaggle never hit it because Trainer's gradient checkpointing already sets
    # use_cache=False (full recompute, q==kv — the proven path). Force the same
    # here so generate() anywhere (Mac, notebooks) takes that proven path.
    # NOTE: generate() reads use_cache from model.generation_config (built from
    # config at load time), NOT model.config — must set BOTH, or the fix is a
    # no-op (verified: setting config alone still crashed with the q=1 mask).
    if hasattr(model, "config"):
        model.config.use_cache = False
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    count = 0
    for block in model.encoder.block:
        ad = _Prefix(model.config.d_model, L).to(next(block.parameters()).device)
        block.layer[0].forward = _wrap_enc_layer(block.layer[0], ad, L)
        block._prefix_adapter = ad  # keeps params registered on the block
        count += 1
    for block in model.decoder.block:
        ad = _Prefix(model.config.d_model, L).to(next(block.parameters()).device)
        block.layer[0].forward = _wrap_dec_self_layer(block.layer[0], ad, L)
        block._prefix_adapter = ad
        count += 1
    return count
