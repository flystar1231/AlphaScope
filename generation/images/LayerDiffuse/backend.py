"""Minimal Forge backend for the single-image Diffusers adapter."""

from types import SimpleNamespace

import torch
from einops import rearrange


def attention_function(query, key, value, heads):
    # Match Diffusers AttnProcessor's head layout and dot-product scaling.
    q, k, v = (rearrange(x, "b t (h d) -> (b h) t d", h=heads) for x in (query, key, value))
    scores = torch.baddbmm(
        q.new_empty(q.size(0), q.size(1), k.size(1)),
        q, k.transpose(1, 2), beta=0, alpha=q.size(2) ** -0.5,
    )
    out = torch.bmm(scores.softmax(dim=-1), v)
    return rearrange(out, "(b h) t d -> b t (h d)", h=heads)


attention = SimpleNamespace(attention_function=attention_function)
# These are imported by the Forge UI patcher, which the adapter never instantiates.
memory_management = utils = None
