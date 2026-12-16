# AlphaScope evaluator

Use the [benchmark environment](../README.md#benchmark-your-model) for your own videos. The installer leaves out plotting libraries and baseline generators. For paper tables, figures and archived clips, see [Reproducing AlphaScope](../docs/reproduce.md).

Run the setup commands from the repository root. Each environment can be reused by running its `source` command in a new shell.

## Five alpha metrics

Python 3.10+ with `venv` is sufficient. The [CPU dependencies](requirements-cpu.txt) cover normalization and scoring. The fitted TSA weights ship with the evaluator.

```sh
bash setup.sh benchmark
source work/envs/eval-cpu/bin/activate
```

## All ten metrics

Use Linux x86_64, Python 3.10–3.12 and an NVIDIA driver compatible with CUDA 12.1. The [GPU dependencies](requirements.txt) add Qwen3-VL and VBench for the five rendered-video metrics. Omit `--download-models` to skip the [weights](metric/models/README.md) (~18 GB).

```sh
bash setup.sh benchmark --gpu --download-models
source work/envs/eval-gpu/bin/activate
```

## Normalize your videos

Start with one folder of straight RGBA PNGs per prompt in `work/native/my-model/rgba_frames/<prompt_id>/`. Use zero-padded filenames in frame order. Put the native frame rate in `work/native/my-model/metadata/<prompt_id>.json` under `generation.fps`. If your videos already match the [input layout](docs/evaluator.md#2-input-contract), skip this step.

Either environment can normalize the clips to 16 frames at 8 fps and 720 × 480. Choose a new or empty output directory.

```sh
python generation/normalize_rgba_run.py \
  --source-dir work/native/my-model \
  --output-dir work/normalized/my-model
```

## Score your videos

Follow the [CPU example](../README.md#evaluate-your-own-videos) or run all ten metrics in the GPU environment. The prompt annotations select the applicable metrics for each clip.

```sh
cd eval
python -m metric.evaluate --run-dir ../work/normalized/my-model \
  --prompt-csv ../data/main150/prompts.csv --metrics all --device cuda \
  --eval-name my-model-all --eval-root ../work/evaluations
```

Read `work/evaluations/runs/my-model-all/summary.csv` from the repository root. For the other prompt sets, change `--prompt-csv` and pass the corresponding YAML file with `--config`.

| Prompt set | Prompts and annotations | Configuration |
| :--- | :--- | :--- |
| Standard 150 | [150 prompts](../data/main150/prompts.csv) | [Default settings](metric/config/defaults.yaml) |
| Expanded 300 | [300 prompts](../data/expanded300/prompts.csv) | [Expanded-set anchors](metric/config/expanded300.yaml) |
| Paraphrases | [81 rewrites](../data/paraphrases81/prompts.csv) | [Paired-study anchors](metric/config/paraphrase81.yaml) |

[Metric definitions](docs/metrics.md) · [Scoring protocol](docs/protocol.md) · [Repository guide](../docs/layout.md)
