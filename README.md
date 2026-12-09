<h1 align="center">AlphaScope</h1>

<p align="center">
  <strong>Evaluating Transparency in Text-to-RGBA Video Generation</strong><br>
  AAAI 2027
</p>

<p align="center">
  Yufei Han<sup>1</sup> &nbsp;·&nbsp; Pengfei Xu<sup>1</sup> &nbsp;·&nbsp; Ruize Han<sup>2</sup><br>
  <sup>1</sup> Shenzhen University &nbsp;·&nbsp; <sup>2</sup> Shenzhen University of Advanced Technology
</p>

<p align="center">
  <a href="data/README.md"><strong>Dataset</strong></a> ·
  <a href="#quick-start"><strong>Quick&nbsp;start</strong></a> ·
  <a href="results/README.md"><strong>Results</strong></a> ·
  <a href="docs/reproduce.md"><strong>Evaluate</strong></a> ·
  <a href="#citation"><strong>Cite</strong></a>
</p>

<picture>
  <source media="(max-width: 600px) and (prefers-reduced-motion: reduce)" srcset="docs/assets/crystal-butterfly-mobile.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/crystal-butterfly.png">
  <source media="(max-width: 600px)" srcset="docs/assets/crystal-butterfly-mobile.gif">
  <img src="docs/assets/crystal-butterfly.gif" width="1140" alt="Three models generate a crystal butterfly fading into view. Checkerboard composites are paired with grayscale alpha mattes. Fade-in scores are 0.000 for LayerFlow, 0.000 for TransPixeler and 0.522 for Wan-Alpha.">
</picture>

*One prompt, three generators.* Each butterfly is composited over the same checkerboard. In the matte, black is transparent and white is opaque. DASC scores how closely the clip follows the requested fade-in. [View a still frame](docs/assets/crystal-butterfly.png).

AlphaScope tests how well a generated video’s transparency holds up when the foreground moves, its edges meet a new background, or the prompt asks for opacity to change. The benchmark pairs **150 prompts** with **five alpha-specific metrics** and **five rendered-video metrics**. The prompts cover opaque objects, fine edges, transparent materials, volumetric effects and dynamic alpha events. Each prompt is scored on the properties it asks for.

## Quick start

Rebuild the main table from the per-video scores with Python 3.10+ and its standard library.

```sh
git clone https://github.com/flystar1231/AlphaScope.git
cd AlphaScope
python3 analysis/leaderboards.py --cohort paper150
```

To inspect the underlying clips, download the **450-video main dataset** (1.84 GB). To compute scores on a clip or on your own model, follow the evaluator walkthrough. [Download the dataset](https://github.com/flystar1231/AlphaScope/releases/tag/review-v0.1.0) · [Run the evaluator](docs/reproduce.md#rescore-an-archived-clip) · [Evaluate your own model](docs/reproduce.md#evaluate-your-own-model)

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

## Citation

```bibtex
@inproceedings{han2027alphascope,
  title     = {{AlphaScope}: Evaluating Transparency in Text-to-{RGBA} Video Generation},
  author    = {Han, Yufei and Xu, Pengfei and Han, Ruize},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
