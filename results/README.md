# Benchmark results

## Main video benchmark

Each metric is computed on the common set of prompts with usable outputs from all three models. The leaderboard gives the mean, the routed and common prompt counts, and the human-study agreement for each metric. Compare models within a row. The five alpha-specific metrics and the five rendered-video controls measure separate properties.

| Output | What it contains |
| :--- | :--- |
| [Full leaderboard](evaluations/metric_spec_1_23_0/evaluator_0_24_0/comparisons/native_model_formal_v1_23_20260726/leaderboard.csv) | All ten metrics for LayerFlow, TransPixeler and Wan-Alpha |
| [Coverage](evaluations/metric_spec_1_23_0/evaluator_0_24_0/comparisons/native_model_formal_v1_23_20260726/coverage.csv) | Valid and unavailable prompt counts for each model and metric |
| [Per-video scores](evaluations/metric_spec_1_23_0/evaluator_0_24_0/comparisons/native_model_formal_v1_23_20260726/per_video_long.csv) | Raw and normalized scores with model, metric, prompt ID and status |

The [alpha metric definitions](../eval/docs/alphavbench_metrics_v1_23_definition.md) explain what a high score means for each property. The [formal protocol](../eval/docs/alphavbench_formal_protocol_v1_23.md) describes prompt routing and aggregation.

### A crystal butterfly fading into view

<picture>
  <source media="(max-width: 600px) and (prefers-reduced-motion: reduce)" srcset="../docs/assets/crystal-butterfly-mobile.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="../docs/assets/crystal-butterfly.png">
  <source media="(max-width: 600px)" srcset="../docs/assets/crystal-butterfly-mobile.gif">
  <img src="../docs/assets/crystal-butterfly.gif" width="1140" alt="Three models generate a crystal butterfly fading into view. Checkerboard composites are paired with grayscale alpha mattes. Fade-in scores are 0.000 for LayerFlow, 0.000 for TransPixeler and 0.522 for Wan-Alpha.">
</picture>

Each model received prompt `rgba_full_0152`. The checkerboard shows the composite. In the alpha matte, black is transparent and white is opaque. DASC scores how closely the clip follows the requested fade-in. [View a still frame](../docs/assets/crystal-butterfly.png).

## Human agreement

Each of the ten metrics was tested on 30 prompts, with three model pairs per prompt. Three raters voted on each pair. A majority for either model gives a directional preference. **Coverage** is the fraction of human-decisive tasks on which the metric also chooses a direction. **Agreement** is the fraction of those covered decisions that match the majority.

For example, TSA agrees on **64 of 81** directional comparisons, for **79.0%** agreement at **100%** coverage. Its paired scores are leave-one-prompt-out predictions. The released vote counts also reproduce the model-pair preference baseline, four-category Fleiss’ κ and prompt-bootstrap confidence intervals. [Per-metric results](evaluations/metric_spec_1_23_0/evaluator_0_24_0/human_studies/ten_metric_human_alignment_20260726/per_metric.csv) · [Per-task counts](evaluations/metric_spec_1_23_0/evaluator_0_24_0/human_studies/ten_metric_human_alignment_20260726/per_task.csv) · [Analysis code](../analysis/human_preferences.py)

## Follow-up experiments

| Study | Outputs |
| :--- | :--- |
| Three-seed stability | [Means and SDs](followup/analysis/seed_mean_sd.csv) · [Pairwise comparisons](followup/analysis/seed_pairwise.csv) · [Ranking checks](followup/analysis/ranking_checks.csv) |
| Expansion to 300 prompts | [Pooled leaderboard](followup/pooled300.csv) · [Original vs. additional prompts](followup/analysis/prompt_expansion.csv) |
| Prompt wording | [Paired paraphrase scores](followup/analysis/paraphrase_pairs.csv) |
| Clip duration | [Full clips and two-second windows](followup/five_second_windows.csv) |
| Transfer to still images | [Per-image BHI](evaluations/metric_spec_1_23_0/evaluator_0_24_0/audits/bhi_static_image_transfer_v1_23_20260726/per_image.csv) · [Per-image TSA](evaluations/metric_spec_1_23_0/evaluator_0_24_0/audits/tsa_static_image_transfer_v1_23_20260726/per_image.csv) |

Follow-up scores carry cohort and seed identifiers. The original main scores are available in the per-video table above. [Follow-up scores](followup/per_item.csv) · [Statistical protocol](followup/analysis/analysis_protocol.txt) · [Rebuild the tables](../docs/reproduce.md#rebuild-the-paper-tables)
