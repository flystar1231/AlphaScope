<h1 align="center">
  <img src="docs/assets/alphascope.svg" width="490" alt="AlphaScope">
</h1>

<h3 align="center">Evaluating Transparency in Text-to-RGBA Video Generation</h3>

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/AAAI-2027-b4233b" alt="AAAI 2027 · Citation"></a>
  <a href="results/README.md"><img src="https://img.shields.io/badge/Leaderboard-1766cb" alt="Leaderboard"></a>
  <a href="#prompt-sets"><img src="https://img.shields.io/badge/Prompt_Suite-7052b5" alt="Prompt Suite"></a>
  <a href="#evaluate-your-own-videos"><img src="https://img.shields.io/badge/Evaluate_your_model-176485?logo=python&amp;logoColor=white" alt="Evaluate your model"></a>
</p>

<a name="overview"></a>

[![AlphaScope overview. Five transparency challenges determine which alpha metrics apply to each generated RGBA video. Five additional metrics score the composited video.](docs/assets/alphascope-overview.png)](docs/assets/alphascope-overview.pdf)

> **AlphaScope** evaluates transparency in text-to-RGBA video generation. Its five challenges test how well models preserve fine edges, render translucent materials and change opacity on cue. We score both the original RGBA layers and the composited videos.

---

<a name="news"></a><a name="updates"></a>

## 🔥 News

- **[12/2026]** Released the AlphaScope [evaluation code](eval/) and prompts for [Standard 150](data/main150/prompts.csv) and [Expanded 300](data/expanded300/prompts.csv).
- **[11/2026]** 🎉 AlphaScope has been accepted to [**AAAI 2027**](https://aaai.org/conference/aaai/aaai-27/)!

<a name="main-results"></a><a name="evaluation-results"></a>

## 🏆 Evaluation Results

[**Standard&nbsp;150**](results/README.md#standard-leaderboard) · [**Expanded&nbsp;300**](results/README.md#expanded-leaderboard) · [Human&nbsp;agreement](results/README.md#human-agreement) · [Per-video&nbsp;scores](results/main150/per_video_long.csv)

<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/alpha-scores-mobile.png">
  <img src="docs/assets/alpha-scores.png" width="1000" alt="Radar charts comparing LayerFlow, TransPixeler and Wan-Alpha on the Standard benchmark (150 prompts) and the Expanded benchmark (300 prompts). Higher scores lie farther from the center.">
</picture>

<a name="quick-start"></a><a name="installation"></a>

## 🔧 Installation

Rebuilding the score tables requires only Python 3.10+ and its standard library.

```sh
git clone --depth 1 https://github.com/flystar1231/AlphaScope.git
cd AlphaScope
```

To score videos, choose one [evaluation environment](eval/setup.sh). The script creates a virtual environment under `work/envs/` and checks the installed packages.

**CPU · Five alpha metrics** — Python 3.10+ with `venv`. No model downloads required.

```sh
bash eval/setup.sh cpu
source work/envs/eval-cpu/bin/activate
```

**GPU · All ten metrics** — Linux x86_64, Python 3.10–3.12 and an NVIDIA driver compatible with CUDA 12.1. Omit `--download-models` to skip the Qwen3-VL and VBench weights (~18 GB).

```sh
bash eval/setup.sh gpu --download-models
source work/envs/eval-gpu/bin/activate
```

[Run all ten metrics](docs/reproduce.md#run-all-ten-metrics) · [Regenerate baseline videos](generation/README.md#environment)

<a name="usage"></a>

## 🚀 Usage

### Reproduce the leaderboards

Run from the repository root. Each command prints one CSV table from the stored per-video scores.

```sh
python3 analysis/leaderboards.py --cohort main150
python3 analysis/leaderboards.py --cohort expanded300
```

[Reproduce the stability and human studies](docs/reproduce.md#rebuild-the-paper-tables) · [Rescore the original model outputs](docs/reproduce.md#rescore-the-original-model-outputs)

### Evaluate your own videos

Generate one clip for each prompt in [Standard 150](data/main150/prompts.csv) and keep the prompt IDs. Put the [normalized outputs](generation/README.md#normalize-and-evaluate) in `work/normalized/my-model/`. Each clip needs straight RGBA frames, a white-background MP4 and metadata. [Input directory structure](eval/docs/evaluator.md#2-input-contract)

With either [environment](#installation) active, run the five alpha metrics. For all ten, use the GPU environment and replace the metrics and device arguments with `--metrics all --device cuda`.

```sh
cd eval
python3 -m metric.evaluate --run-dir ../work/normalized/my-model \
  --prompt-csv ../data/main150/prompts.csv \
  --metrics ATC_interior ATC_boundary BHI TSA DASC --device cpu \
  --eval-name my-model-alpha --eval-root ../work/evaluations
```

Open `work/evaluations/runs/my-model-alpha/summary.csv` from the repository root. For Expanded 300 and the paraphrases, use the [matching prompts and configurations](eval/README.md).

<a name="prompt-sets"></a>

## 📑 Prompt Suite

| Benchmark | Prompts and resources |
| :--- | :--- |
| [**Standard&nbsp;150**](data/main150/prompts.csv) | 30 prompts per challenge for the paper’s main results. [TSA anchors](data/main150/tsa_anchors.json) · [Prompt annotations](data/README.md) |
| [**Expanded&nbsp;300**](data/expanded300/prompts.csv) | 60 prompts per challenge. [150 new prompts](data/expanded300/new_prompts.csv) · [Category counts](data/expanded300/coverage_summary.csv) · [TSA anchors](data/expanded300/tsa_anchors.json) |

**Prompt sensitivity.** The [81 paraphrase pairs](data/paraphrases81/pairs.csv) test whether model rankings change when the wording changes. [Rewrites for evaluation](data/paraphrases81/prompts.csv) · [Paired scores](results/paraphrases81/paired_scores.csv)

[Regenerate baseline videos](generation/README.md) · [Model settings](data/generation_settings.json) · [Run-to-run stability](results/README.md#robustness-and-transfer)

<a name="evaluation-methods"></a>

## 🔬 Evaluation Methods

The prompt annotations select the applicable metrics for each clip. The five alpha metrics use the original foreground colors and alpha channel.

| Metric | What it measures |
| :--- | :--- |
| [ATC-I](eval/docs/evaluator.md#atc-i-and-atc-b) | Stability of the matte inside a moving object |
| [ATC-B](eval/docs/evaluator.md#atc-i-and-atc-b) | Stability of the object’s outer contour |
| [BHI](eval/docs/evaluator.md#bhi) | How cleanly the boundary composites over light and dark backgrounds |
| [TSA](eval/docs/evaluator.md#tsa) | Whether the subject shows the requested transparency, such as light passing through glass |
| [DASC](eval/docs/evaluator.md#dasc) | Whether opacity follows an event such as appearing, dissolving or dispersing |

For the rendered video, [Qwen3-VL](eval/docs/evaluator.md#ta-and-naturalness) judges text alignment and naturalness. [VBench](https://github.com/Vchitect/VBench) measures aesthetic quality, motion smoothness and temporal flickering. The leaderboard reports each metric separately. [Scoring protocol](eval/docs/protocol.md) · [Metric implementations](docs/reproduce.md#metric-implementations)

<a name="repository-layout"></a>

## 📂 Repository Layout

| Folder | What it contains |
| :--- | :--- |
| [data/](data/) | Prompt sets, routing annotations and generation settings. |
| [eval/](eval/) | Metric implementations, evaluator configuration, TSA weights and tests. |
| [analysis/](analysis/) | Scripts to rebuild leaderboards, compare repeated runs, analyze human votes and refit TSA. |
| [results/](results/) | Standard 150 and Expanded 300 leaderboards, per-item scores, paired comparisons and anonymous vote counts. |
| [generation/](generation/) | Optional adapters for regenerating baseline samples and normalizing RGBA videos. |
| [docs/](docs/) | Reproduction instructions and figures from the paper. |

[Guide to the subdirectories](docs/layout.md) · [Evaluation walkthrough](docs/reproduce.md)

<a name="citation"></a>

## ✒️ Citation

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{han2027alphascope,
  title     = {{AlphaScope}: Evaluating Transparency in Text-to-{RGBA} Video Generation},
  author    = {Han, Yufei and Xu, Pengfei and Han, Ruize},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

</details>

The [Apache License 2.0](LICENSE) applies only to AlphaScope’s original source code. [Terms for prompts and model outputs](data/README.md#usage-terms)
