# AlphaScope data

## Core benchmark · 150 prompts

The paper’s main experiment uses 150 prompts, 30 per transparency challenge. LayerFlow, TransPixeler and Wan-Alpha each generated one clip per prompt. The archive contains the inputs used to score those original 450 clips. [Download the archive and SHA-256 checksums (1.84 GB)](https://github.com/flystar1231/AlphaScope/releases/tag/main150)

| File | Contents |
| :--- | :--- |
| [Video prompts](main150/prompts.csv) | Prompt text, category, transparency and motion annotations, and applicable metrics |
| [TSA semantic anchors](main150/tsa_anchors.json) | Expected material or effect and the visual evidence for each applicable prompt |
| [Historical seed records](main150/historical_seeds.csv) | Per-sample evidence, including unknown seeds and inferred process-level seeds |
| [Per-video scores](../results/main150/per_video_long.csv) | Metric, model, prompt ID, evaluation status and measured value |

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

The archive is 1,841,209,789 bytes. Its SHA-256 is `02895aa557c9d249171200bd3f8e84fd2a73226f350965019485ad5aa4ccf2f1`. The [evaluation guide](../docs/reproduce.md#rescore-an-archived-clip) includes the verification and extraction commands.

## Scale expansion · 300 prompts

The full catalog combines the 150 core prompts with 150 new prompts. Each of the five challenges contributes 60 prompts. For the expanded leaderboard, every model generated all 300 clips at seed 1234, including fresh runs of the core 150. Generation uses the per-prompt settings in the seed ledger.

| File | Contents |
| :--- | :--- |
| [Complete 300-prompt catalog](expanded300/prompts.csv) | All prompt text, IDs, categories and routing annotations in evaluator format |
| [150 additions](expanded300/new_prompts.csv) | New prompts only |
| [Category counts](expanded300/coverage_summary.csv) · [Metric counts](expanded300/metric_coverage.csv) | Core, added and combined counts |
| [TSA anchors](expanded300/tsa_anchors.json) | Semantic evidence for all 180 TSA-routed prompts |
| [New-prompt provenance](expanded300/prompt_provenance.csv) | Text hashes, routing templates and drafting method for the 150 additions |
| [Expanded leaderboard](../results/expanded300/leaderboard.csv) | Model scores and common-prompt counts |

## Paraphrases · 81 pairs

For side-by-side original and rewritten text, open the pairs table and read the `original_prompt` and `paraphrase_prompt` columns. Use the rewrite catalog when generating or scoring new outputs. Each pair uses seed 1234 and matching model settings. [81 original–rewrite pairs](paraphrases81/pairs.csv) · [81 rewrites in evaluator format](paraphrases81/prompts.csv) · [Source prompts](paraphrases81/source_prompts.csv) · [Paired scores](../results/paraphrases81/paired_scores.csv)

## Seeds and generation

The seed ledger contains 2,043 records, including 1,350 from the 150 core prompts repeated across three models and three seeds (1234, 2345 and 3456). Join by cohort, model, prompt ID and actual seed. The three-seed, expanded-set and paraphrase runs are distributed as prompts, settings, seeds and measured scores. [Seed ledger](seeds.csv) · [Model settings](generation_settings.json) · [Software environment](evaluation_environment.json) · [Generation commands](../model/README.md)

The static transfer study uses 120 image prompts for BHI and TSA. The duration study scores five-second clips in full and over early or late two-second windows. [Image prompts](static120/prompts.csv) · [Static results](../results/static120/) · [Window scores](../results/clip_duration/per_item.csv)

## Human preferences

The study collected 2,700 judgments across 900 tasks. Each task records anonymous counts for the two model choices, tie and unsure. These counts support the majority, agreement and coverage analyses in the paper. [Task-level vote counts](../results/human/per_task.csv) · [Analysis](../analysis/human_preferences.py)

## Model licenses

Third-party model components retain their upstream licenses. Checkpoints are obtained from their original distributors. [Model sources](../model/README.md#video-checkpoints)
