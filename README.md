<h1 align="center">AlphaScope (AAAI&nbsp;2027)</h1>

<h3 align="center">Evaluating Transparency in Text-to-RGBA Video Generation</h3>

<p align="center">
  Yufei Han<sup>1,2</sup> &nbsp;·&nbsp; Pengfei Xu<sup>1</sup> &nbsp;·&nbsp; Ruize Han<sup>2,3*</sup><br>
  <sup>1</sup> Shenzhen University, Shenzhen, China<br>
  <sup>2</sup> Shenzhen University of Advanced Technology, Shenzhen, China<br>
  <sup>3</sup> Guangdong Laboratory of Artificial Intelligence and Digital Economy (SZ), Shenzhen, China<br>
  <sup>*</sup> Corresponding author
</p>

<p align="center">
  <a href="#prompt-sets"><strong>Prompts</strong></a> ·
  <a href="#quick-start"><strong>Quick&nbsp;start</strong></a> ·
  <a href="results/README.md"><strong>Results</strong></a> ·
  <a href="docs/reproduce.md"><strong>Evaluate</strong></a> ·
  <a href="#repository-layout"><strong>Repository&nbsp;layout</strong></a> ·
  <a href="#citation"><strong>Cite</strong></a>
</p>

[![AlphaScope overview. Five transparency challenges lead to annotated prompts and generated RGBA videos. The annotations determine which alpha metrics apply. Five additional metrics evaluate the composited video.](docs/assets/alphascope-overview.png)](docs/assets/alphascope-overview.pdf)

*Figure 1. AlphaScope overview.* The colored dots show which of the five prompt categories contribute to each alpha metric. [Open the full-size figure (PDF)](docs/assets/alphascope-overview.pdf).

AlphaScope measures how a generated foreground composites, how its transparency holds up under motion, and whether its opacity follows the prompt. Five alpha-specific metrics and five rendered-video metrics cover opaque objects, fine edges, transparent materials, volumetric effects and dynamic alpha events.

## Prompt sets

| Set | Coverage | Files |
| :--- | :--- | :--- |
| **Core benchmark · 150** | 30 prompts per challenge. The original 450 model outputs are available as RGBA frames and rendered video. | [150 prompts](data/main150/prompts.csv) · [Video archive](https://github.com/flystar1231/AlphaScope/releases/tag/main150) |
| **Scale expansion · 300** | The core 150 plus 150 new prompts, giving 60 per challenge. All 300 were evaluated at seed 1234 for each model. | [Complete 300](data/expanded300/prompts.csv) · [150 additions](data/expanded300/new_prompts.csv) · [Leaderboard](results/expanded300/leaderboard.csv) |
| **Paraphrases · 81 pairs** | One rewrite of each of 81 core prompts. Each pair is evaluated with the same model, seed and generation settings. | [Originals and rewrites side by side](data/paraphrases81/pairs.csv) · [81 rewrites for evaluation](data/paraphrases81/prompts.csv) |

## Quick start

Rebuild the 150- and 300-prompt tables from per-video scores using Python 3.10+ and its standard library.

```sh
git clone https://github.com/flystar1231/AlphaScope.git
cd AlphaScope
python3 analysis/leaderboards.py --cohort paper150
python3 analysis/leaderboards.py --cohort expanded300 --seed 1234
```

To inspect the underlying clips, download the **450-video main dataset** (1.84 GB). To compute scores on a clip or on your own model, follow the evaluator walkthrough. [Download the dataset](https://github.com/flystar1231/AlphaScope/releases/tag/main150) · [Run the evaluator](docs/reproduce.md#rescore-an-archived-clip) · [Evaluate your own model](docs/reproduce.md#evaluate-your-own-model)

## Main results

Each row compares LayerFlow (LF), TransPixeler (TP) and Wan-Alpha (WA) on the same prompts. Counts in parentheses give the number with valid scores for all three models out of those assigned to that metric. Higher scores are better within each row.

| Alpha metric | LF | TP | WA |
| :--- | ---: | ---: | ---: |
| ATC-I · interior stability (60/60) | 0.4703 | 0.9315 | **0.9767** |
| ATC-B · boundary stability (59/60) | 0.5314 | 0.7665 | **0.9746** |
| BHI · clean boundaries (59/60) | 0.3936 | 0.6605 | **0.7084** |
| TSA · material or effect (90/90) | 0.4032 | 0.5418 | **0.5886** |
| DASC · opacity changes (30/30) | 0.1390 | 0.1436 | **0.2590** |

In the human study, 48 raters completed 900 pairwise tasks. The five alpha metrics agreed with the human majority on **78.5–79.7%** of the comparisons for which both gave a direction. They gave a direction on **95.4–100%** of human-decisive comparisons. [All ten metrics and human-study results](results/README.md)

## Repository layout

| Folder | What it contains |
| :--- | :--- |
| [data/](data/) | Prompt sets, routing annotations, actual seeds and generation settings. |
| [model/](model/) | Generation adapters for the video and image models, plus RGBA normalization. |
| [eval/](eval/) | Metric implementations, evaluator configuration, TSA weights and tests. |
| [analysis/](analysis/) | Scripts to rebuild leaderboards, compare seeds, analyze human votes and refit TSA. |
| [results/](results/) | Per-item scores, 150- and 300-prompt leaderboards, paired comparisons and anonymous vote counts. |
| [docs/](docs/) | Reproduction instructions and figures from the paper. |

[Guide to the subdirectories](docs/layout.md) · [Evaluation walkthrough](docs/reproduce.md)

## Citation

```bibtex
@inproceedings{han2027alphascope,
  title     = {{AlphaScope}: Evaluating Transparency in Text-to-{RGBA} Video Generation},
  author    = {Han, Yufei and Xu, Pengfei and Han, Ruize},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
