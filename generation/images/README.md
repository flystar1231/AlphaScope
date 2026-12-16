# Static RGBA generation

These optional adapters run the [120 still-image prompts](../../data/static120/prompts.csv). Use the [archived scores](../../results/static120/) for the paper’s results. The original per-image sampling records are incomplete.

Run commands from the AlphaScope root on Linux x86_64 with Python 3.10, Git and CUDA. Choose one baseline below. The [reproduction installer](../../setup.sh) sets up a separate generator environment and fetches the code for that model. Download the checkpoints after activating its environment.

## LayerDiffuse

The adapter connects the upstream [attention layers](https://github.com/lllyasviel/sd-forge-layerdiffuse/tree/b1e66511e3a405a9e671da0755fc5356e033e97f) and [transparent decoder](https://github.com/lllyasviel/LayerDiffuse_DiffusersCLI/tree/3061d9aed52a6c52a13fcf2b196c0fef4d727824) to SD 1.5. It uses the [Realistic Vision V5.1 VAE checkpoint](https://huggingface.co/visible-tactics/realisticVisionV60B1_v51VAE/blob/5107fe2faecf3f136d9bcae4138a78a39517f6e0/realisticVisionV60B1_v51VAE.safetensors) and [LayerDiffuse SD 1.5 weights](https://huggingface.co/LayerDiffusion/layerdiffusion-v1).

```sh
bash setup.sh reproduce --generator LayerDiffuse
source work/envs/generation/LayerDiffuse/bin/activate
dest=work/checkpoints/LayerDiffuse
huggingface-cli download stable-diffusion-v1-5/stable-diffusion-v1-5 \
  --revision 451f4fe16113bff5a5d2269ed5ad43b0592e9a14 --local-dir "$dest/stable-diffusion-v1-5" \
  --include 'model_index.json' 'scheduler/*' 'tokenizer/*' 'text_encoder/*' 'unet/*' 'vae/*' \
  --exclude '*.bin' '*.onnx*' '*.fp16.*' '*.msgpack'
huggingface-cli download visible-tactics/realisticVisionV60B1_v51VAE \
  realisticVisionV60B1_v51VAE.safetensors --local-dir "$dest" \
  --revision 5107fe2faecf3f136d9bcae4138a78a39517f6e0
huggingface-cli download LayerDiffusion/layerdiffusion-v1 \
  layer_sd15_transparent_attn.safetensors layer_sd15_vae_transparent_decoder.safetensors \
  --revision e337e9d7a0f2a6fee6c3580374327380f88d065b --local-dir "$dest"
bash generation/generate.sh LayerDiffuse static120 --limit 1
```

## AlphaVAE

Obtain access to [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and sign in with `huggingface-cli login` after activating the environment. The adapter loads [AlphaVAE weights](https://huggingface.co/o0o0o00o0/AlphaVAE) through Diffusers. Its [runtime](scripts/setup_runtime.sh), [VAE and LoRA](scripts/download_public_weights.sh) and [FLUX components](scripts/download_flux.sh) are installed separately.

```sh
bash setup.sh reproduce --generator AlphaVAE
source work/envs/generation/AlphaVAE/bin/activate
bash generation/images/scripts/download_public_weights.sh AlphaVAE
bash generation/images/scripts/download_flux.sh
bash generation/generate.sh AlphaVAE static120 --limit 1
```

## OmniAlpha

The [OmniAlpha pipeline](https://github.com/Longin-Yu/OmniAlpha/tree/9fc29b3c4ab5d966434b4c7750ef51b8f0c1c4ab) uses the [RL LoRA and RGBA VAE](https://huggingface.co/Longin-Yu/OmniAlpha) with [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509). Install the system `patch` utility first. Setup applies a [PyTorch attention compatibility patch](patches/omnialpha-disable-flash-attn.patch) to the isolated Diffusers installation.

```sh
bash setup.sh reproduce --generator OmniAlpha
source work/envs/generation/OmniAlpha/bin/activate
bash generation/images/scripts/download_public_weights.sh OmniAlpha
bash generation/generate.sh OmniAlpha static120 --limit 1
```

## Outputs

Remove `--limit 1` to process all 120 prompts. Prefix the generation command with `GPU=1` to select a different GPU. The adapters write RGBA PNGs and metadata to `work/native/static120/<model>/`. After a complete run, validate the files with `python generation/images/scripts/validate_outputs.py LayerDiffuse`, substituting the model name as needed.
