# AlphaScope Leaderboard

[AlphaScope](../README.md) · [Standard 150](#standard-leaderboard) · [Expanded 300](#expanded-leaderboard) · [Human study](#human-agreement) · [Robustness and transfer](#robustness-and-transfer)

The tables compare LayerFlow (**LF**), TransPixeler (**TP**) and Wan-Alpha (**WA**). Higher scores are better within each row. **Bold** marks the highest mean. The count in parentheses gives the number of prompts with valid outputs from all three models over the number assigned to that metric. [Metric definitions](../eval/docs/evaluator.md#3-metric-definitions) · [Scoring protocol](../eval/docs/protocol.md)

<a name="main-video-benchmark"></a><a name="standard-leaderboard"></a>

## Standard · 150 prompts

The paper’s main benchmark uses [150 prompts](../data/main150/prompts.csv), 30 per challenge. The three models generated 450 clips. Wan-Alpha leads on all five alpha metrics. TransPixeler has the highest text alignment score.

| Alpha | LF | TP | WA |
| :--- | ---: | ---: | ---: |
| ATC-I (60/60) | 0.4703 | 0.9315 | **0.9767** |
| ATC-B (59/60) | 0.5314 | 0.7665 | **0.9746** |
| BHI (59/60) | 0.3936 | 0.6605 | **0.7084** |
| TSA (90/90) | 0.4032 | 0.5418 | **0.5886** |
| DASC (30/30) | 0.1390 | 0.1436 | **0.2590** |

| Rendered | LF | TP | WA |
| :--- | ---: | ---: | ---: |
| Text alignment (150/150) | 0.7717 | **0.9067** | 0.8800 |
| Natural&shy;ness (150/150) | 0.8517 | 0.9233 | **0.9267** |
| Aesthetic quality (150/150) | 0.4056 | 0.4645 | **0.5171** |
| Motion smooth&shy;ness (120/120) | 0.9631 | 0.9826 | **0.9933** |
| Temporal flickering (106/106) | 0.9631 | 0.9774 | **0.9910** |

[Full leaderboard (CSV)](main150/leaderboard.csv) · [Coverage by model](main150/coverage.csv) · [Per-video scores](main150/per_video_long.csv) · [Download videos](https://github.com/flystar1231/AlphaScope/releases/tag/main150)

<a name="expanded-leaderboard"></a>

## Expanded · 300 prompts

The expanded benchmark doubles each challenge to 60 prompts. Each model generated fresh clips for all [300 prompts](../data/expanded300/prompts.csv), including the original 150. TransPixeler leads on BHI, while Wan-Alpha leads on the other four alpha metrics.

| Alpha | LF | TP | WA |
| :--- | ---: | ---: | ---: |
| ATC-I (119/120) | 0.4318 | 0.9660 | **0.9762** |
| ATC-B (119/120) | 0.5529 | 0.8456 | **0.9871** |
| BHI (118/120) | 0.3785 | **0.7389** | 0.6667 |
| TSA (180/180) | 0.4148 | 0.5374 | **0.5549** |
| DASC (60/60) | 0.1045 | 0.1815 | **0.2199** |

| Rendered | LF | TP | WA |
| :--- | ---: | ---: | ---: |
| Text alignment (300/300) | 0.7425 | **0.8667** | 0.8133 |
| Natural&shy;ness (300/300) | 0.8633 | 0.9475 | **0.9583** |
| Aesthetic quality (300/300) | 0.4068 | 0.4615 | **0.5219** |
| Motion smooth&shy;ness (240/240) | 0.9646 | 0.9869 | **0.9943** |
| Temporal flickering (212/212) | 0.9634 | 0.9837 | **0.9923** |

[Full leaderboard (CSV)](expanded300/leaderboard.csv) · [Original versus new prompts](expanded300/original_vs_new.csv) · [150 additions only](expanded300/new150/comparison.csv) · [Per-item scores](seeded_runs/per_item.csv)

<a name="a-crystal-butterfly-fading-into-view"></a>

<details>
<summary><strong>DASC example</strong> · Does the crystal butterfly gradually fade into view?</summary>

<picture>
  <source media="(max-width: 600px) and (prefers-reduced-motion: reduce)" srcset="../docs/assets/crystal-butterfly-mobile.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="../docs/assets/crystal-butterfly.png">
  <source media="(max-width: 600px)" srcset="../docs/assets/crystal-butterfly-mobile.gif">
  <img src="../docs/assets/crystal-butterfly.gif" width="1140" alt="Three models generate a crystal butterfly fading into view. Checkerboard composites are paired with grayscale alpha mattes. Fade-in scores are 0.000 for LayerFlow, 0.000 for TransPixeler and 0.522 for Wan-Alpha.">
</picture>

Prompt `rgba_full_0152` asks for a crystal butterfly to fade into view. The top row shows each clip on a checkerboard. In the bottom row, a gradual fade-in should take the butterfly’s alpha matte from black toward white. [DASC](../eval/docs/evaluator.md#dasc) measures how closely the change matches the prompt. [View a still frame](../docs/assets/crystal-butterfly.png).

</details>

## Human agreement

Across 900 pairwise tasks, 48 raters contributed 2,700 judgments. The five alpha metrics agree with the human majority on **78.5–79.7%** of comparisons where both express a preference. They cover **95.4–100%** of comparisons with a human preference.

Each of the ten metrics was tested on 30 prompts, with three model pairs per prompt. Three raters voted on each pair. A majority for either model gives a directional preference. **Coverage** is the fraction of human-decisive tasks on which the metric also chooses a direction. **Agreement** is the fraction of those covered decisions that match the majority.

For example, TSA agrees on **64 of 81** directional comparisons, for **79.0%** agreement at **100%** coverage. Its paired scores are leave-one-prompt-out predictions. The released vote counts also reproduce the model-pair preference baseline, four-category Fleiss’ κ and prompt-bootstrap confidence intervals. [Per-metric results](human/per_metric.csv) · [Per-task counts](human/per_task.csv) · [Analysis code](../analysis/human_preferences.py)

## Robustness and transfer

| Study | Outputs |
| :--- | :--- |
| Run-to-run stability | [Means and SDs](three_seeds/means.csv) · [Pairwise comparisons](three_seeds/pairwise.csv) · [Ranking checks](three_seeds/rankings.csv) |
| Prompt wording | [Paired paraphrase scores](paraphrases81/paired_scores.csv) |
| Clip duration | [Full clips and two-second windows](clip_duration/per_item.csv) |
| Transfer to still images | [Per-image BHI](static120/bhi/per_image.csv) · [Per-image TSA](static120/tsa/per_image.csv) |

[Per-item scores](seeded_runs/per_item.csv) · [Statistical protocol](seeded_runs/protocol.txt) · [Rebuild the tables](../docs/reproduce.md#rebuild-the-paper-tables)
