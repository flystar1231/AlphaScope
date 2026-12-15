# Regenerating baseline videos

To reproduce the paper’s Standard 150 scores, [rescore the original model outputs](../docs/reproduce.md#rescore-the-original-model-outputs). To evaluate your own videos, start with [normalization](#normalize-and-evaluate). Only fresh baseline runs need the models below. The [static transfer guide](images/README.md) covers still images.

## Environment

Run commands from the AlphaScope root on Linux with Git 2.39+, Python 3.10 and CUDA. The example uses the CUDA 12.1 build of PyTorch. Replace `transpixeler` with the name of the baseline you want to run.

```sh
python3.10 -m venv work/envs/transpixeler
source work/envs/transpixeler/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
```

Choose one setup below. [setup_models.py](setup_models.py) checks out the pinned inference code under `work/upstream/`. Repeating the command reuses an existing checkout at the requested revision. Use `--check` to inspect source revisions offline.

## Video checkpoints

The download commands place weights in `work/checkpoints/`. Review the upstream terms before downloading. If you already have the files, point the corresponding directories at them with symlinks or pass the path overrides listed below.

### TransPixeler

One GPU. The [TransPixeler pipeline](https://github.com/wileewang/TransPixeler/tree/a704f8037f5ceb93770eb432f9db847ad5a49c27/CogVideoX) uses [CogVideoX-5b](https://huggingface.co/zai-org/CogVideoX-5b) and the [RGBA LoRA](https://huggingface.co/wileewang/TransPixar).

```sh
python -m pip install -r generation/requirements.txt
python generation/setup_models.py TransPixeler
huggingface-cli download zai-org/CogVideoX-5b \
  --revision 8fc5b281006c82b82d34fd2543d2f0ebb4e7e321 --local-dir work/checkpoints/CogVideoX-5b
huggingface-cli download wileewang/TransPixar cogvideox_rgba_lora.safetensors \
  --revision 34d2d93c68bf63698d1cfa751a45cbe0d213e144 --local-dir work/checkpoints/TransPixeler
bash generation/generate.sh TransPixeler main150 --limit 1
```

Use `--model-path` for the base directory and `--lora-path` for the LoRA file.

### LayerFlow

One GPU. [LayerFlow](https://github.com/SihuiJi/LayerFlow/tree/34e88a087ad5efdf0d0efb9832c0ae1efa39462c) uses the [RGBA generation checkpoint](https://huggingface.co/zjuJish/LayerFlow/tree/main/multi-layer-generation-rgba) and [CogVideoX-2b in SAT format](https://huggingface.co/yinaoxiong/LanDiff/tree/30628aaa0f310efc5edef56da095c8cbe859fa43/CogVideoX-2b-sat). The second checkpoint download selects the T5 files and SAT VAE from the LanDiff mirror.

```sh
python -m pip install -r generation/requirements-layerflow.txt
python generation/setup_models.py LayerFlow
huggingface-cli download zjuJish/LayerFlow --include 'multi-layer-generation-rgba/*' \
  --revision a8f4521c5eb9a6387dd9f31a2f9e0d80b881b921 --local-dir work/checkpoints/LayerFlow
huggingface-cli download yinaoxiong/LanDiff \
  --include 'CogVideoX-2b-sat/t5-v1_1-xxl/*' 'CogVideoX-2b-sat/vae/3d-vae.pt' \
  --revision 30628aaa0f310efc5edef56da095c8cbe859fa43 --local-dir work/checkpoints/LayerFlow
bash generation/generate.sh LayerFlow main150 --limit 1
```

`--weights-dir` selects the parent of `multi-layer-generation-rgba/`. `--base-model` selects the directory containing `t5-v1_1-xxl/` and `vae/3d-vae.pt`. The launcher writes temporary copies of the two upstream YAML files with these paths and runs from the SAT directory.

### Wan-Alpha

Two GPUs. The [Wan-Alpha adapter](run_wan_alpha.py) uses [Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B), the [decoder, video LoRA and Gaussian mask](https://huggingface.co/htdong/Wan-Alpha-v2.0/tree/2e99c4e4154db797d18c55d852752ec53c3e1328) and [Lightx2v](https://huggingface.co/Kijai/WanVideo_comfy/tree/main/Lightx2v). Install FlashAttention after PyTorch. A source build requires a matching CUDA toolkit with `nvcc`.

```sh
python -m pip install -r generation/requirements-wan.txt
python -m pip install --no-build-isolation flash-attn==2.6.3
python generation/setup_models.py Wan-Alpha
huggingface-cli download Wan-AI/Wan2.1-T2V-14B \
  --revision a064a6c71f5be440641209c07bf2a5ce7a2ff5e4 --local-dir work/checkpoints/Wan2.1-T2V-14B
huggingface-cli download htdong/Wan-Alpha-v2.0 decoder.bin t2v.safetensors gauss_mask \
  --revision 2e99c4e4154db797d18c55d852752ec53c3e1328 --local-dir work/checkpoints/Wan-Alpha
huggingface-cli download Kijai/WanVideo_comfy \
  Lightx2v/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors \
  --revision 8260d429d19fd7a72304cad059160b95d843913f --local-dir work/checkpoints/Wan-Alpha
CUDA_VISIBLE_DEVICES=0,1 bash generation/generate.sh Wan-Alpha main150 --limit 1
```

Use `--ckpt_dir`, `--vae_lora_checkpoint`, `--lora_path`, `--cache_path_mask` and `--lightx2v_path` to supply existing checkpoints. The [upstream code](https://github.com/WeChatCV/Wan-Alpha/tree/9e5d0533da2dea390bbb0e50c59adfebe5613323) runs with two distributed workers.

## Generate the benchmark sets

Check the first sample under `work/native/main150/run-1/<model>/rgba_frames/rgba_full_0001/`. Remove `--limit 1` to process the complete catalog. For example, with TransPixeler installed, run any of the following independently.

```sh
bash generation/generate.sh TransPixeler main150 --skip-existing
bash generation/generate.sh TransPixeler expanded300
bash generation/generate.sh TransPixeler paraphrases81
```

| Catalog | Inputs | Native output |
| :--- | :--- | :--- |
| [Standard 150](../data/main150/prompts.csv) | Original prompts | `work/native/main150/run-1/<model>/` |
| [Expanded 300](../data/expanded300/prompts.csv) | Original prompts and 150 additions | `work/native/expanded300/run-1/<model>/` |
| [81 paired rewrites](../data/paraphrases81/pairs.csv) | Reworded prompts | `work/native/paraphrases81/run-1/<model>/` |

For the stability study, repeat the `main150` command with `ALPHASCOPE_RUN=2` and `ALPHASCOPE_RUN=3`. Each run gets a separate directory. The [launcher](generate.sh) applies the [recorded settings](../data/generation_settings.json). Fresh generations can differ from the archived clips.

## Normalize and evaluate

The normalizer reads `rgba_frames/<prompt_id>/*.png` and `metadata/<prompt_id>.json`. Use straight RGBA PNGs in zero-padded frame order and record the native frame rate under `generation.fps`. The output directory must be new or empty. This example converts the TransPixeler run to 16 frames at 8 fps and 720 × 480.

```sh
python -m pip install numpy Pillow imageio-ffmpeg
python generation/normalize_rgba_run.py \
  --source-dir work/native/main150/run-1/TransPixeler \
  --output-dir work/normalized/main150/run-1/TransPixeler
```

The normalizer blends encoded sRGB values directly for `rendered_white/` to match the archived VBench inputs. New runs record `compositing_space: numeric_sRGB` and `rendered_preview_version: numeric_source_over` under `generation.normalization`. Earlier versions of this script labeled the same operation as linear. The [evaluator](../eval/docs/evaluator.md#ta-and-naturalness) builds Qwen3-VL’s black/white views separately in linear light.

Use a separate [CPU evaluation environment](../eval/requirements-cpu.txt) to score the first clip. From the AlphaScope root, run the following commands.

```sh
python3.10 -m venv work/envs/evaluation
source work/envs/evaluation/bin/activate
python -m pip install -r eval/requirements-cpu.txt
cd eval
python -m metric.evaluate --run-dir ../work/normalized/main150/run-1/TransPixeler \
  --prompt-csv ../data/main150/prompts.csv --prompt-id rgba_full_0001 \
  --metrics ATC_interior BHI --device cpu --eval-name first-clip --eval-root ../work/evaluations
```

Read `work/evaluations/runs/first-clip/summary.csv`. After generating the full catalog, normalize it to a fresh directory and [run all five alpha metrics](../docs/reproduce.md#evaluate-your-own-model). Use the matching prompt CSV and TSA configuration for Expanded 300 or the 81 rewrites.
