# Image-model source and weight revisions

- `sd-forge-layerdiffuse`: local repository backup at
  `b1e66511e3a405a9e671da0755fc5356e033e97f`
- `LayerDiffuse_DiffusersCLI`: <https://github.com/lllyasviel/LayerDiffuse_DiffusersCLI.git>
  at `3061d9aed52a6c52a13fcf2b196c0fef4d727824`
- `AlphaVAE`: <https://github.com/o0o0o00o0/AlphaVAE.git>
  at `4415ef7edb9aa4f4614b5bbc6aafae33292a5ea1`
- `OmniAlpha`: <https://github.com/Longin-Yu/OmniAlpha.git>
  at `9fc29b3c4ab5d966434b4c7750ef51b8f0c1c4ab`

## Weight selections

- LayerDiffuse: local independent copies of the SD1.5 base, RealisticVision V6,
  `layer_sd15_transparent_attn`, transparent decoder, and transparent encoder. Byte-for-byte
  comparison against the LD+AD source copies passed; source and backup have distinct inodes.
- AlphaVAE: `o0o0o00o0/AlphaVAE` at
  `243b8a40878be799f3924894a3b90090d26b861d` → `finetune_VAE/*`, plus the gated
  `black-forest-labs/FLUX.1-dev` Diffusers components. The duplicate monolithic FLUX checkpoint is
  excluded. The FLUX repository revision resolved from Hugging Face `main` is
  `3de623fc3c33e44ffbe2bad470d0f45bccf2eb21`.
- OmniAlpha: `Longin-Yu/OmniAlpha` at
  `7c1abfaaa09fefb862624865cf64440d2aacc05a` → only `rl/*` and `vae_rgba/*`. The SFT LoRA and
  unrelated task assets are deliberately excluded. The shared base is
  `Qwen/Qwen-Image-Edit-2509` at `d3968ef930e841f4c73640fb8afa3b306a78167e`.

The Hugging Face revisions above were resolved from each repository's `main` branch on
2026-07-16. Downloads use the files selected from those repositories rather than unneeded
monolithic or task-specific checkpoints.
