# AlphaScope

**AlphaScope: Evaluating Transparency in Text-to-RGBA Video Generation** benchmarks how well generated RGBA videos preserve transparency over time, composite cleanly, and realize the requested material or event. This repository pairs Metric Spec **1.23.0** with Evaluator **0.24.0**.

主实验的 150 条提示词和 450 段原始评测素材见[主实验数据包](https://github.com/flystar1231/AlphaScope/releases/tag/review-v0.1.0)。三种子实验与 300 条提示词实验的[实际种子表](data/followup_seeds.csv)逐条记录模型、提示词和 seed。人评以[匿名逐题票数](results/evaluations/metric_spec_1_23_0/evaluator_0_24_0/human_studies/ten_metric_human_alignment_20260726/per_task.csv)提供。

## Data and reported scores

| Experiment | Inputs | Results |
| --- | --- | --- |
| Main video benchmark | [150 prompts and routing annotations](eval/prompt/rgba_bench_core_v1_6.csv), [TSA anchors](eval/prompt/tsa_semantic_anchors_v1.json), [archived RGBA media](https://github.com/flystar1231/AlphaScope/releases/tag/review-v0.1.0) | [Per-video scores](results/evaluations/metric_spec_1_23_0/evaluator_0_24_0/comparisons/native_model_formal_v1_23_20260726/per_video_long.csv), [leaderboard and coverage](results/evaluations/metric_spec_1_23_0/evaluator_0_24_0/comparisons/native_model_formal_v1_23_20260726) |
| Three generation seeds | Original 150 prompts × 3 models × seeds **1234, 2345, 3456** | [1,350 run records within the seed ledger](data/followup_seeds.csv), [per-item scores](results/followup/per_item.csv), [seed-level means and SDs](results/followup/analysis/seed_mean_sd.csv) |
| Pooled 300-prompt benchmark | [Original 150 + 150 new prompts](data/expanded/prompt_catalog_combined300.csv), [anchors](data/expanded/tsa_semantic_anchors_combined300.json), seed **1234** for each prompt and model | [Pooled results](results/followup/pooled300.csv), [per-item scores](results/followup/per_item.csv) |
| Paraphrase and clip-length studies | [81 original–rewrite pairs](data/paraphrases/paired_prompts.csv), seed **1234** | [Paired results](results/followup/analysis/paraphrase_pairs.csv), [five-second window scores](results/followup/five_second_windows.csv) |
| Static transfer | [120 prompts](eval/prompt/rgba_image_transfer_v1.csv), three image models | [Per-image BHI and TSA scores](results/evaluations/metric_spec_1_23_0/evaluator_0_24_0/audits) |
| Human preference validation | [900 tasks with four vote counts per task](results/evaluations/metric_spec_1_23_0/evaluator_0_24_0/human_studies/ten_metric_human_alignment_20260726/per_task.csv) | [Metric agreement and intervals](results/evaluations/metric_spec_1_23_0/evaluator_0_24_0/human_studies/ten_metric_human_alignment_20260726/per_metric.csv), [analysis code](analysis/human_preferences.py) |

The historical main table uses one archived output per model and prompt. The pooled-300 table uses the original prompts **regenerated at seed 1234**, combined with the additional 150 prompts at the same seed. The [historical seed ledger](data/historical_seeds.csv) preserves the distinction between recorded, missing and inferred process-level evidence. The [follow-up ledger](data/followup_seeds.csv) stores actual sampler seeds. Its 2,043 rows cover three-seed, expansion and paraphrase generation. See the [generation instructions](model/README.md) for the fixed-per-prompt settings.

## Rebuild the paper tables

From the repository root, the following commands use Python 3.10+ and its standard library. Each prints a CSV. The common-prompt set is computed separately for each metric.

```sh
python3 analysis/leaderboards.py --cohort paper150
python3 analysis/leaderboards.py --cohort pooled300 --seed 1234
python3 analysis/three_seeds.py
python3 analysis/human_preferences.py
```

The main video table gives Wan-Alpha ATC-I **0.9767** on **60/60** prompts. The pooled-300 table gives TransPixeler BHI **0.7389** on the **118/120** shared valid prompts. The human table reconstructs the 2-of-3 majority, directional coverage and agreement, the leave-one-prompt-out model-pair baseline, four-category Fleiss’ κ, and 95% prompt-bootstrap intervals. For TSA, **64/81** directional comparisons agree and κ rounds to **0.217**. The paired automatic scores in the TSA rows are held-out predictions.

## Rescore the archived videos

Download `alphascope-main150.tar.gz` and its checksum from the [private review release](https://github.com/flystar1231/AlphaScope/releases/tag/review-v0.1.0). The archive is **1,841,209,886 bytes**. It contains 7,200 lossless straight RGBA PNG frames and 450 white-background MP4s in the original evaluation layout. Metadata uses portable paths. Each file has its own SHA-256 inside the archive.

```sh
shasum -a 256 -c alphascope-main150.sha256
mkdir -p eval/media
tar -xzf alphascope-main150.tar.gz -C eval/media --strip-components=1
python3 -m pip install -r eval/requirements-cpu.txt
cd eval
python3 -m metric.evaluate --run-dir media/video/Wan-Alpha \
  --prompt-csv prompt/rgba_bench_core_v1_6.csv --prompt-id rgba_full_0001 \
  --metrics ATC_interior BHI --device cpu --eval-name smoke --eval-root ../work/evaluations
```

For this sample, BHI rounds to **0.740125**. The five alpha metrics run on CPU. To run the complete ten-metric suite, install [the full dependencies](eval/requirements.txt) in an appropriate Torch/CUDA environment, then run `python -m pip install --no-deps vbench==0.1.5`. From `eval/`, use `python metric/models/download_models.py --all` to obtain the external evaluator weights. Pass `--metrics all --device cuda` and omit `--prompt-id` to score a full run.

## Metric definitions and calibration

| Technical Supplement | Metric | Implementation |
| --- | --- | --- |
| D.1 | ATC-I and ATC-B | [Alpha motion and consistency](eval/metric/metrics/alpha_lowlevel.py) |
| D.2 | BHI | [Boundary halo scoring](eval/metric/metrics/alpha_boundary_quality.py) |
| D.3 | TSA | [Semantic evidence](eval/metric/metrics/tsa.py), [frozen scoring head](eval/eval_model_weights/tsa_v7_formal.json) |
| D.4 | DASC | [Dynamic alpha event scoring](eval/metric/metrics/dasc.py) |

The [metric specification](eval/docs/alphavbench_metrics_v1_23_definition.md) and [evaluation protocol](eval/docs/alphavbench_formal_protocol_v1_23.md) describe the applicable samples, metric direction and aggregation rules. With the CPU dependencies installed, run `python3 analysis/refit_tsa.py` from the repository root to refit the TSA head using the [13-dimensional features and auxiliary training pairs](data/tsa). The script also checks all 90 held-out predictions. From `eval/`, run `python3 -m unittest discover -s tests` for the evaluator regression suite.

## Review status

This is a private review version. The project code and dataset license will be selected before public distribution. The bundled upstream model components retain their own license files. External model checkpoints are obtained from their original distributors. The [recorded environment](data/followup_environment.json) describes the follow-up evaluator. The original main runs have incomplete environment and seed records.
