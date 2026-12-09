from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.unets.unet_2d_blocks import UNetMidBlock2D, get_down_block, get_up_block
from safetensors.torch import load_file as load_safetensors


class LoRALinearLayer(nn.Module):
    def __init__(self, original: nn.Linear, rank: int):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, rank, bias=False)
        self.up = nn.Linear(rank, original.out_features, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        original_weight = self.original.weight.to(hidden_states)
        original_bias = self.original.bias.to(hidden_states) if self.original.bias is not None else None
        weight = original_weight + torch.mm(self.up.weight, self.down.weight).to(hidden_states)
        return torch.nn.functional.linear(hidden_states, weight, original_bias)


class LayerDiffuseAttentionUnit(nn.Module):
    """SD1.5 foreground-only LayerDiffuse attention replacement for a 2D UNet."""

    def __init__(self, module: nn.Module, rank: int):
        super().__init__()
        self.original_module = module
        self.heads = module.heads
        self.to_q_lora = LoRALinearLayer(module.to_q, rank)
        self.to_k_lora = LoRALinearLayer(module.to_k, rank)
        self.to_v_lora = LoRALinearLayer(module.to_v, rank)
        self.to_out_lora = LoRALinearLayer(module.to_out[0], rank)

        hidden_size = module.to_k.out_features
        self.temporal_i = nn.Linear(hidden_size, hidden_size)
        self.temporal_n = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        self.temporal_q = nn.Linear(hidden_size, hidden_size)
        self.temporal_k = nn.Linear(hidden_size, hidden_size)
        self.temporal_v = nn.Linear(hidden_size, hidden_size)
        self.temporal_o = nn.Linear(hidden_size, hidden_size)

    def _attention(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        module = self.original_module
        query = module.head_to_batch_dim(query)
        key = module.head_to_batch_dim(key)
        value = module.head_to_batch_dim(value)
        probabilities = module.get_attention_scores(query, key, None)
        return module.batch_to_head_dim(torch.bmm(probabilities, value))

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **_: object,
    ) -> torch.Tensor:
        if attention_mask is not None:
            raise NotImplementedError("LayerDiffuse SD1.5 adapter does not support an explicit attention mask")
        context = encoder_hidden_states if encoder_hidden_states is not None else hidden_states
        query = self.to_q_lora(hidden_states)
        key = self.to_k_lora(context)
        value = self.to_v_lora(context)
        attention_output = self._attention(query, key, value)
        attention_output = self.to_out_lora(attention_output)
        attention_output = self.original_module.to_out[1](attention_output)

        modified = hidden_states + attention_output
        temporal = self.temporal_i(self.temporal_n(modified))
        batch, tokens, channels = temporal.shape
        # The official foreground-only SD1.5 adapter is configured with
        # frames=1. Its temporal attention therefore operates across a
        # one-element frame axis for each spatial token, not across tokens.
        temporal = temporal.reshape(batch * tokens, 1, channels)
        temporal = self._attention(
            self.temporal_q(temporal),
            self.temporal_k(temporal),
            self.temporal_v(temporal),
        )
        temporal = self.temporal_o(temporal).reshape(batch, tokens, channels)
        return modified + temporal - hidden_states

    def load_layerdiffuse_state(self, state_dict: dict[str, torch.Tensor], layer_index: int) -> None:
        prefix = f"hookers.layers.{layer_index}."
        mapping = {
            "to_q_lora.down.weight": "to_q_lora.0.down.weight",
            "to_q_lora.up.weight": "to_q_lora.0.up.weight",
            "to_k_lora.down.weight": "to_k_lora.0.down.weight",
            "to_k_lora.up.weight": "to_k_lora.0.up.weight",
            "to_v_lora.down.weight": "to_v_lora.0.down.weight",
            "to_v_lora.up.weight": "to_v_lora.0.up.weight",
            "to_out_lora.down.weight": "to_out_lora.0.down.weight",
            "to_out_lora.up.weight": "to_out_lora.0.up.weight",
            "temporal_i.weight": "temporal_i.weight",
            "temporal_i.bias": "temporal_i.bias",
            "temporal_n.weight": "temporal_n.weight",
            "temporal_n.bias": "temporal_n.bias",
            "temporal_q.weight": "temporal_q.weight",
            "temporal_q.bias": "temporal_q.bias",
            "temporal_k.weight": "temporal_k.weight",
            "temporal_k.bias": "temporal_k.bias",
            "temporal_v.weight": "temporal_v.weight",
            "temporal_v.bias": "temporal_v.bias",
            "temporal_o.weight": "temporal_o.weight",
            "temporal_o.bias": "temporal_o.bias",
        }
        local = {target: state_dict[prefix + source] for target, source in mapping.items()}
        self.load_state_dict(local, strict=False)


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
        rank = int(state_dict[f"hookers.layers.{layer_index}.to_q_lora.0.down.weight"].shape[0])
        unit = LayerDiffuseAttentionUnit(original, rank)
        unit.load_layerdiffuse_state(state_dict, layer_index)
        parameter = next(original.parameters())
        unit.to(device=parameter.device, dtype=parameter.dtype)
        setattr(parent, attribute_name, unit)
        patched.append(name)
    return patched


def zero_module(module: nn.Module) -> nn.Module:
    for parameter in module.parameters():
        parameter.detach().zero_()
    return module


class UNet1024(ModelMixin, ConfigMixin):
    @register_to_config
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 4,
        down_block_types: tuple[str, ...] = (
            "DownBlock2D", "DownBlock2D", "DownBlock2D", "DownBlock2D",
            "AttnDownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D",
        ),
        up_block_types: tuple[str, ...] = (
            "AttnUpBlock2D", "AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D",
            "UpBlock2D", "UpBlock2D", "UpBlock2D",
        ),
        block_out_channels: tuple[int, ...] = (32, 32, 64, 128, 256, 512, 512),
        layers_per_block: int = 2,
        norm_num_groups: int = 4,
    ):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, block_out_channels[0], kernel_size=3, padding=1)
        self.latent_conv_in = zero_module(nn.Conv2d(4, block_out_channels[2], kernel_size=1))
        self.down_blocks = nn.ModuleList()
        output_channel = block_out_channels[0]
        for index, block_type in enumerate(down_block_types):
            input_channel = output_channel
            output_channel = block_out_channels[index]
            self.down_blocks.append(get_down_block(
                block_type,
                num_layers=layers_per_block,
                in_channels=input_channel,
                out_channels=output_channel,
                temb_channels=None,
                add_downsample=index != len(block_out_channels) - 1,
                resnet_eps=1e-5,
                resnet_act_fn="silu",
                resnet_groups=norm_num_groups,
                attention_head_dim=8,
                downsample_padding=1,
                resnet_time_scale_shift="default",
                downsample_type="conv",
                dropout=0.0,
            ))
        self.mid_block = UNetMidBlock2D(
            in_channels=block_out_channels[-1], temb_channels=None, dropout=0.0,
            resnet_eps=1e-5, resnet_act_fn="silu", output_scale_factor=1,
            resnet_time_scale_shift="default", attention_head_dim=8,
            resnet_groups=norm_num_groups, attn_groups=None, add_attention=True,
        )
        self.up_blocks = nn.ModuleList()
        reversed_channels = list(reversed(block_out_channels))
        output_channel = reversed_channels[0]
        for index, block_type in enumerate(up_block_types):
            previous_output_channel = output_channel
            output_channel = reversed_channels[index]
            input_channel = reversed_channels[min(index + 1, len(reversed_channels) - 1)]
            self.up_blocks.append(get_up_block(
                block_type,
                num_layers=layers_per_block + 1,
                in_channels=input_channel,
                out_channels=output_channel,
                prev_output_channel=previous_output_channel,
                temb_channels=None,
                add_upsample=index != len(reversed_channels) - 1,
                resnet_eps=1e-5,
                resnet_act_fn="silu",
                resnet_groups=norm_num_groups,
                attention_head_dim=8,
                resnet_time_scale_shift="default",
                upsample_type="conv",
                dropout=0.0,
            ))
        self.conv_norm_out = nn.GroupNorm(
            num_groups=norm_num_groups,
            num_channels=block_out_channels[0],
            eps=1e-5,
        )
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(block_out_channels[0], out_channels, kernel_size=3, padding=1)

    def forward(self, pixel: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        sample_latent = self.latent_conv_in(latent)
        sample = self.conv_in(pixel)
        residuals = (sample,)
        for index, down_block in enumerate(self.down_blocks):
            if index == 3:
                sample = sample + sample_latent
            sample, block_residuals = down_block(hidden_states=sample, temb=None)
            residuals += block_residuals
        sample = self.mid_block(sample, None)
        for up_block in self.up_blocks:
            block_residuals = residuals[-len(up_block.resnets):]
            residuals = residuals[:-len(up_block.resnets)]
            sample = up_block(sample, block_residuals, None)
        return self.conv_out(self.conv_act(self.conv_norm_out(sample)))


class TransparentVAEDecoder(nn.Module):
    def __init__(self, checkpoint_path: Path, device: torch.device, dtype: torch.dtype):
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.model = UNet1024(in_channels=3, out_channels=4)
        self.model.load_state_dict(load_safetensors(str(checkpoint_path), device="cpu"), strict=True)
        self.model.to(device=device, dtype=dtype).eval()

    @torch.no_grad()
    def decode(self, latent: torch.Tensor, pixel: torch.Tensor, augmented: bool = False) -> torch.Tensor:
        latent = latent.to(device=self.device, dtype=self.dtype)
        pixel = pixel.to(device=self.device, dtype=self.dtype).clamp(0, 1)
        if not augmented:
            return self.model(pixel, latent).clip(0, 1)
        outputs = []
        for flip in (False, True):
            for rotation in range(4):
                feed_pixel = torch.flip(pixel, dims=(3,)) if flip else pixel
                feed_latent = torch.flip(latent, dims=(3,)) if flip else latent
                feed_pixel = torch.rot90(feed_pixel, rotation, dims=(2, 3))
                feed_latent = torch.rot90(feed_latent, rotation, dims=(2, 3))
                output = self.model(feed_pixel, feed_latent).clip(0, 1)
                output = torch.rot90(output, -rotation, dims=(2, 3))
                outputs.append(torch.flip(output, dims=(3,)) if flip else output)
        return torch.median(torch.stack(outputs), dim=0).values
