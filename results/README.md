# Benchmark results

## Main video benchmark

Each metric is computed on the common set of prompts with usable outputs from all three models. The leaderboard gives the mean, the routed and common prompt counts, and the human-study agreement for each metric. Compare models within a row. The five alpha-specific metrics and the five rendered-video controls measure separate properties.

| Output | What it contains |
| :--- | :--- |
| [Full leaderboard](main150/leaderboard.csv) | All ten metrics for LayerFlow, TransPixeler and Wan-Alpha |
| [Coverage](main150/coverage.csv) | Valid and unavailable prompt counts for each model and metric |
| [Per-video scores](main150/per_video_long.csv) | Raw and normalized scores with model, metric, prompt ID and status |

The [alpha metric definitions](../eval/docs/metrics.md) explain what a high score means for each property. The [formal protocol](../eval/docs/protocol.md) describes prompt routing and aggregation.

### A crystal butterfly fading into view

<picture>
  <source media="(max-width: 600px) and (prefers-reduced-motion: reduce)" srcset="../docs/assets/crystal-butterfly-mobile.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="../docs/assets/crystal-butterfly.png">
  <source media="(max-width: 600px)" srcset="../docs/assets/crystal-butterfly-mobile.gif">
  <img src="../docs/assets/crystal-butterfly.gif" width="1140" alt="Three models generate a crystal butterfly fading into view. Checkerboard composites are paired with grayscale alpha mattes. Fade-in scores are 0.000 for LayerFlow, 0.000 for TransPixeler and 0.522 for Wan-Alpha.">
</picture>

Each model received prompt `rgba_full_0152`. The checkerboard shows the composite. In the alpha matte, black is transparent and white is opaque. DASC scores how closely the clip follows the requested fade-in. [View a still frame](../docs/assets/crystal-butterfly.png).

## Scale expansion · 300 prompts

Each model was evaluated at seed 1234 on all 300 prompts. The expanded table pools 150 regenerated core prompts and 150 additions. Each metric uses the same valid prompts across models. [300-prompt leaderboard](expanded300/leaderboard.csv) · [Core versus new prompts](expanded300/original_vs_new.csv) · [Full prompt catalog](../data/expanded300/prompts.csv)

## Human agreement

Each of the ten metrics was tested on 30 prompts, with three model pairs per prompt. Three raters voted on each pair. A majority for either model gives a directional preference. **Coverage** is the fraction of human-decisive tasks on which the metric also chooses a direction. **Agreement** is the fraction of those covered decisions that match the majority.

For example, TSA agrees on **64 of 81** directional comparisons, for **79.0%** agreement at **100%** coverage. Its paired scores are leave-one-prompt-out predictions. The released vote counts also reproduce the model-pair preference baseline, four-category Fleiss’ κ and prompt-bootstrap confidence intervals. [Per-metric results](human/per_metric.csv) · [Per-task counts](human/per_task.csv) · [Analysis code](../analysis/human_preferences.py)

## Robustness and transfer

| Study | Outputs |
| :--- | :--- |
| Three-seed stability | [Means and SDs](three_seeds/means.csv) · [Pairwise comparisons](three_seeds/pairwise.csv) · [Ranking checks](three_seeds/rankings.csv) |
| Prompt wording | [Paired paraphrase scores](paraphrases81/paired_scores.csv) |
| Clip duration | [Full clips and two-second windows](clip_duration/per_item.csv) |
| Transfer to still images | [Per-image BHI](static120/bhi/per_image.csv) · [Per-image TSA](static120/tsa/per_image.csv) |

The table of seeded runs includes cohort, model, prompt ID and actual seed. [Per-item scores](seeded_runs/per_item.csv) · [Statistical protocol](seeded_runs/protocol.txt) · [Rebuild the tables](../docs/reproduce.md#rebuild-the-paper-tables)
