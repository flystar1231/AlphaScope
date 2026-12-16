# Reproducing AlphaScope

Run commands from the repository root unless a block changes directories.

## Rebuild the paper tables

Python 3.10+ and its standard library are sufficient. Each command prints a CSV.

```sh
python3 analysis/leaderboards.py --cohort main150
python3 analysis/leaderboards.py --cohort expanded300
python3 analysis/three_seeds.py
python3 analysis/human_preferences.py
```

Check Wan-Alpha’s ATC-I on Standard 150 (**0.9767**, 60/60 usable prompts) and TransPixeler’s BHI on Expanded 300 (**0.7389**, 118/120). The expanded table includes fresh generations of the original 150 prompts. For the original experiment, some sampling and environment records are incomplete. Use the archived clips to reproduce its scores. [Prompts and run records](../data/README.md) · [Result files](../results/README.md)

### Statistical protocol

Each leaderboard averages a metric over prompts with valid scores for all three models. Missing scores stay missing. `main150` selects scores from the original Standard 150 runs. `expanded300` combines fresh runs on the original prompts (`rerun150`) and the 150 additions (`new150`) under the same sampling settings. The two sets contain different prompts, so we report their separate means without a paired test.

For the stability analysis, we use the same prompts across all nine model–run combinations for each metric. We report the mean and sample standard deviation of the three run means. Each of the 10,000 bootstrap replicates resamples prompts within subcategories, keeping all three models and runs together. The intervals describe variation across prompts conditional on the observed runs.

For the 81 paraphrase pairs, we match the model, random seed and generation settings within each pair. `paraphrases81` reports the rewrite scores. The [paired table](../results/paraphrases81/paired_scores.csv) includes the originals. We did not apply a multiple-comparison correction or an equivalence test.

### Rebuild the radar charts

The [plotting script](../eval/tools/plot_model_comparison_radar.py) reads both leaderboards and plots the five alpha metrics on their original 0–1 scale. It writes the desktop and mobile PNGs to `docs/assets/`. To use the same typeface as the figures, pass `--font-dir` with a directory containing `Rubik-Regular.ttf` and `Rubik-Bold.ttf`. The default font is DejaVu Sans.

```sh
python3 -m pip install matplotlib
python3 eval/tools/plot_model_comparison_radar.py
```

To plot one run, pass a `comparison.csv` or `leaderboard.csv` path and optionally `--png` or `--svg` for the output file.

<a name="rescore-an-archived-clip"></a>

## Rescore the original model outputs

For the paper’s main experiment, LayerFlow, TransPixeler and Wan-Alpha each generated one video per prompt on [Standard 150](../data/main150/prompts.csv). We archived these 450 outputs so you can recompute the reported scores without running the generators. You can skip the archive when [evaluating your own model](#evaluate-your-own-model) or [rebuilding the tables from stored scores](#rebuild-the-paper-tables).

Download [`alphascope-main150.tar.gz` (1.84 GB)](https://github.com/flystar1231/AlphaScope/releases/tag/main150) to the repository root. Each archived clip contains 16 lossless straight RGBA frames at 720 × 480 and 8 fps, plus the white-background MP4 used for rendered-video metrics.

```text
alphascope-main150/
├── prompts/
├── samples.csv
└── video/<model>/
    ├── rgba_frames/<prompt_id>/000000.png … 000015.png
    ├── rendered_white/<prompt_id>.mp4
    └── metadata/<prompt_id>.json
```

Extract the archive from the repository root. For the example below, use Python 3.10+ with `venv`. If you already have the [GPU environment](#run-all-ten-metrics) active, skip the two CPU setup lines.

```sh
mkdir -p eval/media
tar -xzf alphascope-main150.tar.gz -C eval/media --strip-components=1
bash eval/setup.sh cpu
source work/envs/eval-cpu/bin/activate
```

Score the rotating red apple from Wan-Alpha. This example reads its RGBA frames and computes interior temporal consistency and boundary halo incidence. BHI should round to **0.740125**.

```sh
cd eval
python3 -m metric.evaluate --run-dir media/video/Wan-Alpha \
  --prompt-csv ../data/main150/prompts.csv --prompt-id rgba_full_0001 \
  --metrics ATC_interior BHI --device cpu --eval-name smoke --eval-root ../work/evaluations
```

## Run all ten metrics

Use Linux x86_64, Python 3.10–3.12 with `venv` and an NVIDIA driver compatible with CUDA 12.1. From the repository root, install the [GPU dependencies](../eval/requirements.txt) and download the Qwen3-VL and VBench weights (about 18 GB).

```sh
bash eval/setup.sh gpu --download-models
source work/envs/eval-gpu/bin/activate
```

The [setup script](../eval/setup.sh) installs PyTorch 2.4.0 and torchvision 0.19.0 with CUDA 12.1. It installs VBench 0.1.5 separately to keep Transformers 4.57.1 for Qwen3-VL. See the [recorded package versions](../data/evaluation_environment.json) for the repeated runs, Expanded 300 and paraphrases.

To install packages only, omit `--download-models`. Download the weights later with `python eval/metric/models/download_models.py --all` in the activated environment.

The script looks for a compatible Python on first setup and reuses the environment on later runs. To select an interpreter, prefix the setup command with `PYTHON_BIN=python3.10`. If your package mirror lacks a wheel, prefix the command with `PIP_INDEX_URL=https://pypi.org/simple` to use PyPI for that run.

This example uses the [archived Wan-Alpha outputs](#rescore-the-original-model-outputs). To score your own videos, substitute your normalized run directory and the matching prompt CSV.

```sh
cd eval
python3 -m metric.evaluate --run-dir media/video/Wan-Alpha \
  --prompt-csv ../data/main150/prompts.csv --metrics all --device cuda \
  --eval-name wan-alpha-main --eval-root ../work/evaluations
```

## Evaluate your own model

Generate clips for the [Standard 150 prompt catalog](../data/main150/prompts.csv) and preserve each prompt ID. Use the [normalization command](../generation/README.md#normalize-and-evaluate) to produce 16 frames at 8 fps and 720 × 480. To regenerate a baseline, follow the [separate model setup](../generation/README.md).

Activate either [evaluation environment](../README.md#installation). For normalized output at `work/normalized/my-model`, run the five alpha metrics with the command below from `eval/`. The routing annotations determine which metrics apply to each prompt.

```sh
python3 -m metric.evaluate --run-dir ../work/normalized/my-model \
  --prompt-csv ../data/main150/prompts.csv \
  --metrics ATC_interior ATC_boundary BHI TSA DASC --device cpu \
  --eval-name my-model-alpha --eval-root ../work/evaluations
```

For Expanded 300, use `--prompt-csv ../data/expanded300/prompts.csv --config metric/config/expanded300.yaml`. For the 81 rewrites, use `--prompt-csv ../data/paraphrases81/prompts.csv --config metric/config/paraphrase81.yaml`. Each configuration selects the matching TSA anchors. [Expanded 300](../data/expanded300/prompts.csv) · [Original–rewrite pairs](../data/paraphrases81/pairs.csv) · [Generation records](../data/seeds.csv)

## Metric implementations

| Supplement section | Metric | Implementation |
| :--- | :--- | :--- |
| D.1 | ATC-I and ATC-B · interior and boundary temporal consistency | [Flow alignment and alpha consistency](../eval/metric/metrics/alpha_lowlevel.py) |
| D.2 | BHI · boundary halo incidence | [Compositing artifacts](../eval/metric/metrics/alpha_boundary_quality.py) |
| D.3 | TSA · transparency semantic alignment | [Semantic evidence](../eval/metric/metrics/tsa.py) · [Frozen scoring head](../eval/weights/tsa.json) |
| D.4 | DASC · dynamic alpha semantic consistency | [Event scoring](../eval/metric/metrics/dasc.py) |

To refit the TSA head from the 13-dimensional features and auxiliary training pairs, install the CPU requirements and run `python3 analysis/refit_tsa.py` from the repository root. It also checks all 90 held-out predictions. Run `python3 -m unittest discover -s tests` from `eval/` for the evaluator tests. [TSA calibration data](../data/tsa) · [Metric specification](../eval/docs/metrics.md) · [Evaluation protocol](../eval/docs/protocol.md)
