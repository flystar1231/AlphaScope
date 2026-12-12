# Generating benchmark samples

Run these commands from the repository root. Use a separate environment for each generator, its upstream dependencies and any gated checkpoints. The three generation adapters expose the models' native output. Normalize the result before running the scorer.

## Video checkpoints

- [LayerFlow](https://github.com/SihuiJi/LayerFlow) uses the CogVideoX-2b SAT T5/VAE and its RGBA checkpoint. Place `CogVideoX-2b-sat/{t5-v1_1-xxl,vae}` and `multi-layer-generation-rgba` under `model/model_weights/LayerFlow/`, or set the paths in a copy of the model YAML. The launcher runs from the vendor SAT directory.
- [TransPixeler](https://github.com/wileewang/TransPixar) uses CogVideoX-5b and its RGBA LoRA. Supply both paths on the command line.
- [Wan-Alpha](https://github.com/WeChatCV/Wan-Alpha) uses Wan2.1-T2V-14B, the Wan-Alpha decoder and LoRA, Lightx2v and the Gaussian mask cache. Supply the original checkpoints to the launcher.
- For LayerDiffuse, AlphaVAE and OmniAlpha, see the [image generator setup](models/T2I/README.md) and [pinned revisions](models/T2I/manifests/SOURCE_REVISIONS.md).

## Generate the benchmark sets

The [launcher](tools/generate.sh) selects the prompt file and sampling settings for each run. The examples use [Standard 150](../data/main150/prompts.csv). Choose a model and set its checkpoint paths. To run [Expanded 300](../data/expanded300/prompts.csv), replace `main150` with `expanded300`. Use `paraphrases81` for the [paired rewrites](../data/paraphrases81/pairs.csv).

```sh
bash model/tools/generate.sh LayerFlow main150

bash model/tools/generate.sh TransPixeler main150 \
  --model-path /path/to/CogVideoX-5b --lora-path /path/to/cogvideox_rgba_lora.safetensors

bash model/tools/generate.sh Wan-Alpha main150 \
  --ckpt_dir /path/to/Wan2.1-T2V-14B \
  --vae_lora_checkpoint /path/to/decoder.bin --lora_path /path/to/t2v.safetensors \
  --lightx2v_path /path/to/lightx2v.safetensors --cache_path_mask /path/to/gauss_mask
```

Video outputs go to `work/native/<suite>/run-<run>/<model>/`. For the stability study, run each `main150` command once as shown, then prefix it with `ALPHASCOPE_RUN=2` and `ALPHASCOPE_RUN=3` for the other repetitions. Expanded 300 and the rewrites use the same sampling settings as the first repetition. [Per-sample records](../data/seeds.csv) · [Model settings](../data/generation_settings.json)

## Normalize and evaluate

```sh
python3 model/tools/normalize_rgba_run.py --source-dir work/native/main150/run-1/TransPixeler \
  --output-dir work/normalized/main150/run-1/TransPixeler --target-frames 16 \
  --target-fps 8 --target-width 720 --target-height 480
```

Run the evaluator on `work/normalized/main150/run-1/TransPixeler` as in the [evaluation guide](../docs/reproduce.md#evaluate-your-own-model). When scoring Expanded 300, use `--config metric/config/expanded300.yaml` from `eval/` so the TSA anchors match the catalog. Use `metric/config/paraphrase81.yaml` for the paired-rewrite catalog. To reproduce the original main table, use the archived, normalized inputs in the release.
