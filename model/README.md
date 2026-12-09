# Generating benchmark samples

Run these commands from the repository root. Use a separate environment for each generator, its upstream dependencies and any gated checkpoints. The three generation adapters expose the models' native output. Normalize the result before running the scorer.

## Video checkpoints

- [LayerFlow](https://github.com/SihuiJi/LayerFlow) uses the CogVideoX-2b SAT T5/VAE and its RGBA checkpoint. Place `CogVideoX-2b-sat/{t5-v1_1-xxl,vae}` and `multi-layer-generation-rgba` under `model/model_weights/LayerFlow/`, or set the paths in a copy of the model YAML. The launcher runs from the vendor SAT directory.
- [TransPixeler](https://github.com/wileewang/TransPixar) uses CogVideoX-5b and its RGBA LoRA. Supply both paths on the command line.
- [Wan-Alpha](https://github.com/WeChatCV/Wan-Alpha) uses Wan2.1-T2V-14B, the Wan-Alpha decoder and LoRA, Lightx2v and the Gaussian mask cache. Supply the original checkpoints to the launcher.
- For LayerDiffuse, AlphaVAE and OmniAlpha, see the [image generator setup](models/T2I/README.md) and [pinned revisions](models/T2I/manifests/SOURCE_REVISIONS.md).

## Generate the benchmark sets

Use the [per-sample seed ledger](../data/seeds.csv). Original 150-prompt repetitions use 1234, 2345 and 3456. New 150-prompt examples and paired rewrites use 1234. Every model restarts its sampling generator for **each prompt**. A seed identifies a repetition within a model. It does not define a shared latent across different generators. The [generation settings](../data/generation_settings.json) record model-specific precision, sampler, guidance, frames and normalization inputs.

LayerFlow resets Python, NumPy, PyTorch CPU/CUDA and the SAT model-parallel RNG tracker before each prompt in fixed-seed mode. TransPixeler passes the exact seed into its CUDA generator in this mode. Wan-Alpha passes the specified seed into each mask-generation call on all participating ranks. For the 300-prompt scale expansion, point the launcher at `data/expanded300/prompts.csv` and use 1234. For the 81 paired rewrites, use `data/paraphrases81/prompts.csv` at the same seed. [All 300 prompts](../data/expanded300/prompts.csv) · [Original and rewritten text](../data/paraphrases81/pairs.csv)

```sh
python model/tools/run_layerflow.py --prompt-csv data/main150/prompts.csv \
  --output-dir work/native/LayerFlow_1234 --seed 1234 --fixed-seed-per-prompt

python model/tools/run_transpixeler_batch.py --prompt-csv data/main150/prompts.csv \
  --model-path /path/to/CogVideoX-5b --lora-path /path/to/cogvideox_rgba_lora.safetensors \
  --output-dir work/native/TransPixeler_1234 --status-path work/transpixeler.jsonl \
  --base-seed 1234 --fixed-seed-per-prompt

torchrun --standalone --nproc_per_node=2 model/tools/run_wan_alpha_original.py \
  --csv_path data/main150/prompts.csv --output_dir work/native/WanAlpha_1234 \
  --model_name Wan-Alpha --base_seed 1234 --ulysses_size 2 --dit_fsdp --t5_cpu \
  --fsdp_cpu_offload false --offload_model false --ckpt_dir /path/to/Wan2.1-T2V-14B \
  --vae_lora_checkpoint /path/to/decoder.bin --lora_path /path/to/t2v.safetensors \
  --lightx2v_path /path/to/lightx2v.safetensors --cache_path_mask /path/to/gauss_mask
```

## Normalize and evaluate

```sh
python model/tools/normalize_rgba_run.py --source-dir work/native/TransPixeler_1234 \
  --output-dir work/normalized/TransPixeler_1234 --target-frames 16 \
  --target-fps 8 --target-width 720 --target-height 480
```

Run the evaluator on `work/normalized/TransPixeler_1234` as in the [evaluation guide](../docs/reproduce.md#evaluate-your-own-model). When scoring the 300-prompt catalog, use `--config metric/config/expanded300.yaml` from `eval/` so the TSA anchors match the catalog. Use `metric/config/paraphrase81.yaml` for the paired-rewrite catalog. The historical main table can be rescored directly using the archived, normalized inputs in the release.
