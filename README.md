<h1 align="center">
  <img src="docs/assets/alphascope.svg" width="490" alt="AlphaScope">
</h1>

<h3 align="center">Evaluating Transparency in Text-to-RGBA Video Generation</h3>

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/AAAI-2027-b4233b" alt="AAAI 2027 · Citation"></a>
  <a href="results/README.md"><img src="https://img.shields.io/badge/Leaderboard-1766cb" alt="Leaderboard"></a>
  <a href="#prompt-sets"><img src="https://img.shields.io/badge/Prompt_Suite-7052b5" alt="Prompt Suite"></a>
  <a href="https://github.com/flystar1231/AlphaScope/releases/tag/main150"><img src="https://img.shields.io/badge/Dataset-450_videos-007d69" alt="Download 450 videos"></a>
  <a href="#evaluate-your-own-videos"><img src="https://img.shields.io/badge/Evaluate_your_model-176485?logo=python&amp;logoColor=white" alt="Evaluate your model"></a>
</p>

<p align="center">
  Yufei Han<sup>1,2</sup> &nbsp;·&nbsp; Pengfei Xu<sup>1</sup> &nbsp;·&nbsp; Ruize Han<sup>2,3*</sup><br>
  <sup>1</sup> Shenzhen University, Shenzhen, China<br>
  <sup>2</sup> Shenzhen University of Advanced Technology, Shenzhen, China<br>
  <sup>3</sup> Guangdong Laboratory of Artificial Intelligence and Digital Economy (SZ), Shenzhen, China<br>
  <sup>*</sup> Corresponding author
</p>

## Table of Contents

- [Overview](#overview) · [Updates](#updates) · [Evaluation Results](#evaluation-results) · [Human Study](results/README.md#human-agreement)
- [Installation](#installation) · [Usage](#usage) · [Evaluation Methods](#evaluation-methods)
- [Prompt Suite](#prompt-sets) · [Standard&nbsp;150](data/main150/prompts.csv) · [Expanded&nbsp;300](data/expanded300/prompts.csv) · [81&nbsp;pairs](data/paraphrases81/pairs.csv)
- [Model Info](model/README.md#video-checkpoints) · [Repository&nbsp;Layout](#repository-layout) · [Citation](#citation)

<a name="overview"></a>

## 📣 Overview

[![AlphaScope overview. Five transparency challenges determine which alpha metrics apply to each generated RGBA video. Five additional metrics score the composited video.](docs/assets/alphascope-overview.png)](docs/assets/alphascope-overview.pdf)

**AlphaScope** benchmarks transparency in text-to-RGBA video generation across five challenges, from preserving individual strands of a feather to making a crystal butterfly fade into view. The paper’s [**Standard 150**](data/main150/prompts.csv) benchmark uses 30 prompts per challenge. [**Expanded 300**](data/expanded300/prompts.csv) keeps all 150 original prompts and adds 30 more per challenge.

We evaluate foreground color and opacity together using **five reference-free alpha metrics**. Prompt annotations determine which metrics apply to each clip. We report the results alongside **five rendered-video metrics** and compare the metrics’ pairwise judgments with [human preferences](results/README.md#human-agreement). This reveals where models differ in edge quality, material transparency and stability over time.

<a name="updates"></a>

## 🔥 Updates

- **[12/2026]** Added the [Expanded 300 leaderboard](results/README.md#expanded-leaderboard) and a prompt sensitivity test with [81 paraphrase pairs](data/paraphrases81/pairs.csv).
- **[12/2026]** The [Standard 150 archive](https://github.com/flystar1231/AlphaScope/releases/tag/main150) includes 450 RGBA videos from LayerFlow, TransPixeler and Wan-Alpha.

<a name="main-results"></a><a name="evaluation-results"></a>

## 🏆 Evaluation Results

[**Standard&nbsp;150**](results/README.md#standard-leaderboard) · [**Expanded&nbsp;300**](results/README.md#expanded-leaderboard) · [Human&nbsp;agreement](results/README.md#human-agreement) · [Per-video&nbsp;scores](results/main150/per_video_long.csv)

<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/alpha-scores-mobile.png">
  <img src="docs/assets/alpha-scores.png" width="1000" alt="Radar charts comparing LayerFlow, TransPixeler and Wan-Alpha on the Standard benchmark (150 prompts) and the Expanded benchmark (300 prompts). Higher scores lie farther from the center.">
</picture>

**Wan-Alpha** leads on every alpha metric in Standard 150. In Expanded 300, **TransPixeler** takes the lead on [boundary quality (BHI)](results/expanded300/original_vs_new.csv). Both charts use the same scale, with higher scores farther from the center.

<a name="quick-start"></a><a name="installation"></a>

## 🔧 Installation

Clone the repository with Git. Rebuilding the score tables requires only Python 3.10+ and its standard library.

```sh
git clone https://github.com/flystar1231/AlphaScope.git
cd AlphaScope
```

To score RGBA frames on CPU, install the dependencies for the five alpha metrics.

```sh
python3 -m pip install -r eval/requirements-cpu.txt
```

The full evaluation also scores the rendered videos using Qwen3-VL and VBench. [GPU setup and model downloads](docs/reproduce.md#run-all-ten-metrics) · [Generator checkpoints](model/README.md#video-checkpoints)

<a name="usage"></a>

## 🚀 Usage

### Reproduce the leaderboards

Run from the repository root. Each command prints one CSV table from the stored per-video scores.

```sh
python3 analysis/leaderboards.py --cohort paper150
python3 analysis/leaderboards.py --cohort expanded300
```

[Reproduce the stability and human studies](docs/reproduce.md#rebuild-the-paper-tables) · [Rescore a sample clip on CPU](docs/reproduce.md#rescore-an-archived-clip)

### Evaluate your own videos

Generate one clip for each prompt in [Standard 150](data/main150/prompts.csv) and keep the prompt IDs. Put the [normalized outputs](model/README.md#normalize-and-evaluate) in `work/normalized/my-model/`. Each clip needs straight RGBA frames, a white-background MP4 and metadata. [Input directory structure](eval/docs/evaluator.md#2-input-contract)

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
| [**Standard&nbsp;150**](data/main150/prompts.csv) | 30 prompts per challenge for the paper’s main results. [TSA anchors](data/main150/tsa_anchors.json) · [Archive contents](data/README.md) |
| [**Expanded&nbsp;300**](data/expanded300/prompts.csv) | 60 prompts per challenge. [150 new prompts](data/expanded300/new_prompts.csv) · [Category counts](data/expanded300/coverage_summary.csv) · [TSA anchors](data/expanded300/tsa_anchors.json) |

**Prompt sensitivity.** The [81 paraphrase pairs](data/paraphrases81/pairs.csv) test whether model rankings change when the wording changes. [Rewrites for evaluation](data/paraphrases81/prompts.csv) · [Paired scores](results/paraphrases81/paired_scores.csv)

[**Download all 450 RGBA videos from Standard 150 (1.84 GB)**](https://github.com/flystar1231/AlphaScope/releases/tag/main150) · [Verify and extract](docs/reproduce.md#rescore-an-archived-clip)

[Generation commands](model/README.md#generate-the-benchmark-sets) · [Model settings](data/generation_settings.json) · [Run-to-run stability](results/README.md#robustness-and-transfer)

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
| [model/](model/) | Generation adapters for the video and image models, plus RGBA normalization. |
| [eval/](eval/) | Metric implementations, evaluator configuration, TSA weights and tests. |
| [analysis/](analysis/) | Scripts to rebuild leaderboards, compare repeated runs, analyze human votes and refit TSA. |
| [results/](results/) | Standard 150 and Expanded 300 leaderboards, per-item scores, paired comparisons and anonymous vote counts. |
| [docs/](docs/) | Reproduction instructions and figures from the paper. |

[Guide to the subdirectories](docs/layout.md) · [Evaluation walkthrough](docs/reproduce.md)

<a name="citation"></a>

## ✒️ Citation

```bibtex
@inproceedings{han2027alphascope,
  title     = {{AlphaScope}: Evaluating Transparency in Text-to-{RGBA} Video Generation},
  author    = {Han, Yufei and Xu, Pengfei and Han, Ruize},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
