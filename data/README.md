# AlphaScope data

## Main dataset

The paper’s main experiment uses 150 prompts, 30 per transparency challenge. LayerFlow, TransPixeler and Wan-Alpha each generated one clip per prompt. The archive contains the inputs used to score those original 450 clips. [Download the archive and SHA-256 checksums (1.84 GB)](https://github.com/flystar1231/AlphaScope/releases/tag/review-v0.1.0)

| File | Contents |
| :--- | :--- |
| [Video prompts](../eval/prompt/rgba_bench_core_v1_6.csv) | Prompt text, category, transparency and motion annotations, and applicable metrics |
| [TSA semantic anchors](../eval/prompt/tsa_semantic_anchors_v1.json) | Expected material or effect and the visual evidence for each applicable prompt |
| [Historical seed records](historical_seeds.csv) | Per-sample evidence, including unknown seeds and inferred process-level seeds |
| [Per-video scores](../results/evaluations/metric_spec_1_23_0/evaluator_0_24_0/comparisons/native_model_formal_v1_23_20260726/per_video_long.csv) | Metric, model, prompt ID, evaluation status and measured value |

Each archived clip contains 16 lossless straight RGBA frames at 720 × 480 and 8 fps, plus the white-background MP4 used for rendered-video metrics. For prompt `rgba_full_0152`, the three-model comparison shows each full frame on a neutral checkerboard alongside its stored alpha channel. [View the comparison](../results/README.md#a-crystal-butterfly-fading-into-view).

```text
alphascope-main150/
├── prompts/
├── samples.csv
├── video/<model>/
│   ├── rgba_frames/<prompt_id>/000000.png … 000015.png
│   ├── rendered_white/<prompt_id>.mp4
│   └── metadata/<prompt_id>.json
└── SHA256SUMS
```

The archive is 1,841,209,886 bytes. Its SHA-256 is `6498062bcbfd1912b0574a7a24aeba63f29e5a53ff2decf76be1df855fc852dc`. The [evaluation guide](../docs/reproduce.md#rescore-an-archived-clip) includes the verification and extraction commands.

## Additional experiments

The additional video experiments are distributed as prompt catalogs, generation settings, actual sampler seeds and per-item results. The [generation guide](../model/README.md) gives the model-specific commands.

| Experiment | Inputs and generation settings | Results |
| :--- | :--- | :--- |
| Three seeds | Original 150 prompts × 3 models × seeds **1234, 2345 and 3456**. Each generator resets its sampler for every prompt. | [Per-item scores](../results/followup/per_item.csv) · [Seed means and SDs](../results/followup/analysis/seed_mean_sd.csv) |
| Expanded 300 prompts | The original 150 **regenerated at seed 1234**, plus 150 new prompts at that seed. [Combined catalog](expanded/prompt_catalog_combined300.csv) · [TSA anchors](expanded/tsa_semantic_anchors_combined300.json) | [Pooled scores](../results/followup/pooled300.csv) |
| Paraphrases | 81 original prompts paired with one rewrite each, compared at seed **1234**. [Paired prompts](paraphrases/paired_prompts.csv) | [Per-pair results](../results/followup/analysis/paraphrase_pairs.csv) |
| Clip length | Five-second clips scored in full and over early or late two-second windows | [Window scores](../results/followup/five_second_windows.csv) |
| Static transfer | 120 image prompts evaluated with three image generators. [Prompt catalog](../eval/prompt/rgba_image_transfer_v1.csv) | [BHI](../results/evaluations/metric_spec_1_23_0/evaluator_0_24_0/audits/bhi_static_image_transfer_v1_23_20260726/per_image.csv) · [TSA](../results/evaluations/metric_spec_1_23_0/evaluator_0_24_0/audits/tsa_static_image_transfer_v1_23_20260726/per_image.csv) |

The follow-up ledger contains 2,043 generation records, including 1,350 from the three-seed study. Match on cohort, model, prompt ID and actual seed when reproducing a follow-up run. [Seed ledger](followup_seeds.csv) · [Model settings](expanded/model_configs.json) · [Recorded environment](followup_environment.json)

## Human preferences

The study collected 2,700 judgments across 900 tasks. Each task records anonymous counts for the two model choices, tie and unsure. These counts support the majority, agreement and coverage analyses in the paper. [Task-level vote counts](../results/evaluations/metric_spec_1_23_0/evaluator_0_24_0/human_studies/ten_metric_human_alignment_20260726/per_task.csv) · [Analysis](../analysis/human_preferences.py)

## Distribution

This private review release includes the authors’ code and data. The authors will select licenses for these materials before public distribution. Bundled upstream components retain their respective license files. External model checkpoints are available from their original distributors.
