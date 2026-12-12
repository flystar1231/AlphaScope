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

**AlphaScope** tests generated RGBA videos for halos along object edges, flicker in moving mattes, and missed transparency cues such as glass that looks opaque or a butterfly that never fades in.

## Table of Contents

- [Overview](#overview) · [Updates](#updates) · [Evaluation Results](#evaluation-results) · [Human Study](results/README.md#human-agreement)
- [Installation](#installation) · [Usage](#usage) · [Evaluation Methods](#evaluation-methods)
- [Prompt Suite](#prompt-sets) · [Core&nbsp;150](data/main150/prompts.csv) · [Expanded&nbsp;300](data/expanded300/prompts.csv) · [81&nbsp;pairs](data/paraphrases81/pairs.csv)
- [Sampled Videos](#sampled-videos) · [Model Info](model/README.md#video-checkpoints) · [Repository&nbsp;Layout](#repository-layout) · [Citation](#citation)

<a name="overview"></a>

## 📣 Overview

[![AlphaScope overview. Five transparency challenges determine which alpha metrics apply to each generated RGBA video. Five additional metrics score the composited video.](docs/assets/alphascope-overview.png)](docs/assets/alphascope-overview.pdf)

*Figure 1.* Each prompt specifies the transparency expected of the subject and how it should change over time. The colored dots show which prompt categories contribute to each metric. [Full-size overview (PDF)](docs/assets/alphascope-overview.pdf)

<a name="updates"></a>

## 🔥 Updates

- **December 2026** · The [450-video archive](https://github.com/flystar1231/AlphaScope/releases/tag/main150) includes the original RGBA frames, white-background renders and generation metadata for three models.
- **December 2026** · The [300-prompt suite](data/expanded300/prompts.csv) doubles each challenge from 30 prompts to 60. The [81 paraphrase pairs](data/paraphrases81/pairs.csv) test how model rankings respond to changes in wording.

<a name="main-results"></a><a name="evaluation-results"></a>

## 🏆 Evaluation Results

[**Core leaderboard**](results/README.md#main-video-benchmark) · [**Expanded leaderboard**](results/README.md#expanded-leaderboard) · [Human agreement](results/README.md#human-agreement) · [Per-video scores](results/main150/per_video_long.csv)

<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/alpha-scores-mobile.png">
  <img src="docs/assets/alpha-scores.png" width="1000" alt="Five alpha metrics on the 150- and 300-prompt suites. Wan-Alpha leads on all five core metrics. On the expanded suite TransPixeler leads on BHI and Wan-Alpha leads on the other four.">
</picture>

Each spoke runs from 0 to 1, with higher scores farther from the center. Counts show how many prompts yielded valid scores for all three models out of those assigned to the metric.

**Boundary quality (BHI)** is the only alpha metric where the leader changes. Wan-Alpha leads TransPixeler on the core suite (0.7084 vs. 0.6605). TransPixeler leads on the expanded suite (0.7389 vs. 0.6667), where each model generated all 300 clips at seed 1234. [Core and added prompts compared](results/expanded300/original_vs_new.csv)

**Human study.** Across 900 pairwise tasks, 48 raters contributed 2,700 judgments. The five alpha metrics agree with the human majority on **78.5–79.7%** of comparisons where both express a preference. They cover **95.4–100%** of comparisons with a human preference. [Vote counts](results/human/per_task.csv) · [Agreement by metric](results/human/per_metric.csv)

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
python3 analysis/leaderboards.py --cohort expanded300 --seed 1234
```

[Reproduce the three-seed and human studies](docs/reproduce.md#rebuild-the-paper-tables) · [Rescore a sample clip on CPU](docs/reproduce.md#rescore-an-archived-clip)

### Evaluate your own videos

Generate one clip per [core prompt](data/main150/prompts.csv) and keep the prompt IDs. Put the [normalized outputs](model/README.md#normalize-and-evaluate) in `work/normalized/my-model/`. Each clip needs straight RGBA frames, a white-background MP4 and metadata. [Input directory structure](eval/docs/evaluator.md#2-input-contract)

```sh
cd eval
python3 -m metric.evaluate --run-dir ../work/normalized/my-model \
  --prompt-csv ../data/main150/prompts.csv \
  --metrics ATC_interior ATC_boundary BHI TSA DASC --device cpu \
  --eval-name my-model-alpha --eval-root ../work/evaluations
```

Open `work/evaluations/runs/my-model-alpha/summary.csv` from the repository root. For the expanded suite and the paraphrases, use the [matching prompts and configurations](eval/README.md).

<a name="prompt-sets"></a>

## 📑 Prompt Suite

| Suite | What to use |
| :--- | :--- |
| [**Core 150**](data/main150/prompts.csv) | 30 prompts per challenge for the main benchmark. [TSA anchors](data/main150/tsa_anchors.json) · [Original seed records](data/main150/historical_seeds.csv) |
| [**Expanded 300**](data/expanded300/prompts.csv) | The 150 core prompts plus [150 new prompts](data/expanded300/new_prompts.csv). [Category counts](data/expanded300/coverage_summary.csv) · [TSA anchors](data/expanded300/tsa_anchors.json) |
| [**81 pairs**](data/paraphrases81/pairs.csv) | Originals and paraphrases side by side, matched by model, seed and generation settings. [81 rewrites for evaluation](data/paraphrases81/prompts.csv) · [Paired scores](results/paraphrases81/paired_scores.csv) |

For the three-seed study, generate the core prompts with 1234, 2345 and 3456. The expanded and paraphrase runs use 1234. [Per-sample seeds](data/seeds.csv) · [Generation settings](data/generation_settings.json) · [Generation commands](model/README.md#generate-the-benchmark-sets)

<a name="sampled-videos"></a>

## 🎬 Sampled Videos

[**Download the 450 core videos and checksums (1.84 GB)**](https://github.com/flystar1231/AlphaScope/releases/tag/main150) · [Archive contents](data/README.md) · [Verify and extract](docs/reproduce.md#rescore-an-archived-clip)

LayerFlow, TransPixeler and Wan-Alpha each generated one clip per core prompt. Each clip contains 16 lossless RGBA frames at 720 × 480 and 8 fps, a white-background MP4 and generation metadata.

<picture>
  <source media="(max-width: 600px) and (prefers-reduced-motion: reduce)" srcset="docs/assets/crystal-butterfly-mobile.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/crystal-butterfly.png">
  <source media="(max-width: 600px)" srcset="docs/assets/crystal-butterfly-mobile.gif">
  <img src="docs/assets/crystal-butterfly.gif" width="1140" alt="Three models generate a crystal butterfly fading into view. Checkerboard composites are paired with grayscale alpha mattes. Fade-in scores are 0.000 for LayerFlow, 0.000 for TransPixeler and 0.522 for Wan-Alpha.">
</picture>

The prompt asks for a crystal butterfly that slowly fades into view. Watch the grayscale matte to see when the butterfly becomes visible. DASC measures how closely that change follows the requested fade. [View a still frame](docs/assets/crystal-butterfly.png) · [Sample details](results/README.md#a-crystal-butterfly-fading-into-view)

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
| [data/](data/) | Prompt sets, routing annotations, actual seeds and generation settings. |
| [model/](model/) | Generation adapters for the video and image models, plus RGBA normalization. |
| [eval/](eval/) | Metric implementations, evaluator configuration, TSA weights and tests. |
| [analysis/](analysis/) | Scripts to rebuild leaderboards, compare seeds, analyze human votes and refit TSA. |
| [results/](results/) | Per-item scores, 150- and 300-prompt leaderboards, paired comparisons and anonymous vote counts. |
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
