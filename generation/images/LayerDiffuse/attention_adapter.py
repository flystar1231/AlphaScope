"""Connect the foreground-only Forge attention weights to a Diffusers SD1.5 UNet."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file as load_safetensors


class DiffusersAttention(nn.Module):
    def __init__(self, module, weights):
        super().__init__()
        from lib_layerdiffusion.attention_sharing import AttentionSharingUnit

        # Forge keeps the original projections in lists. Register the original
        # attention so pipeline.to(device) moves these parameters as well.
        self.original = module
        rank = weights["to_q_lora.0.down.weight"].shape[0]
        self.unit = AttentionSharingUnit(module, frames=1, use_control=False, rank=rank)
        self.unit.load_state_dict(weights, strict=True)

    def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        if attention_mask is not None:
            raise ValueError("LayerDiffuse SD1.5 expects unmasked attention")
        # No per-frame conditioning override is needed for a single image.
        options = {"cond_mark": hidden_states.new_zeros(hidden_states.shape[0])}
        return self.unit(hidden_states, context=encoder_hidden_states, transformer_options=options)


def _iter_attention_modules(unet: nn.Module) -> Iterable[tuple[str, nn.Module, str]]:
    for down_index, down_block in enumerate(unet.down_blocks):
        for attention_index, attention in enumerate(getattr(down_block, "attentions", [])):
            block = attention.transformer_blocks[0]
            yield f"down_blocks.{down_index}.attentions.{attention_index}.attn1", block, "attn1"
            yield f"down_blocks.{down_index}.attentions.{attention_index}.attn2", block, "attn2"
    for up_index, up_block in enumerate(unet.up_blocks):
        for attention_index, attention in enumerate(getattr(up_block, "attentions", [])):
            block = attention.transformer_blocks[0]
            yield f"up_blocks.{up_index}.attentions.{attention_index}.attn1", block, "attn1"
            yield f"up_blocks.{up_index}.attentions.{attention_index}.attn2", block, "attn2"
    for attention_index, attention in enumerate(getattr(unet.mid_block, "attentions", [])):
        block = attention.transformer_blocks[0]
        yield f"mid_block.attentions.{attention_index}.attn1", block, "attn1"
        yield f"mid_block.attentions.{attention_index}.attn2", block, "attn2"


def apply_layerdiffuse_attention(unet: nn.Module, checkpoint_path: Path) -> list[str]:
    state_dict = load_safetensors(str(checkpoint_path), device="cpu")
    targets = list(_iter_attention_modules(unet))
    if len(targets) != 32:
        raise RuntimeError(f"Expected 32 SD1.5 attention targets, found {len(targets)}")
    patched: list[str] = []
    for layer_index, (name, parent, attribute_name) in enumerate(targets):
        original = getattr(parent, attribute_name)
        prefix = f"hookers.layers.{layer_index}."
        weights = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        unit = DiffusersAttention(original, weights)
        parameter = next(original.parameters())
        unit.to(device=parameter.device, dtype=parameter.dtype)
        setattr(parent, attribute_name, unit)
        patched.append(name)
    return patched
