# AlphaScope data

## Standard · 150 prompts

The paper’s main experiment uses 150 prompts, 30 per transparency challenge. LayerFlow, TransPixeler and Wan-Alpha each generated one clip per prompt. The archive contains the inputs used to score those original 450 clips. [Download the archive (1.84 GB)](https://github.com/flystar1231/AlphaScope/releases/tag/main150)

| File | Contents |
| :--- | :--- |
| [Video prompts](main150/prompts.csv) | Prompt text, category, transparency and motion annotations, and applicable metrics |
| [TSA semantic anchors](main150/tsa_anchors.json) | Expected material or effect and the visual evidence for each applicable prompt |
| [Archived sampling records](main150/historical_seeds.csv) | Per-sample records, with missing values and process-level estimates marked separately |
| [Per-video scores](../results/main150/per_video_long.csv) | Metric, model, prompt ID, evaluation status and measured value |

Each archived clip contains 16 lossless straight RGBA frames at 720 × 480 and 8 fps, plus the white-background MP4 used for rendered-video metrics.

```text
alphascope-main150/
├── prompts/
├── samples.csv
└── video/<model>/
    ├── rgba_frames/<prompt_id>/000000.png … 000015.png
    ├── rendered_white/<prompt_id>.mp4
    └── metadata/<prompt_id>.json
```

The [evaluation guide](../docs/reproduce.md#rescore-an-archived-clip) shows how to extract the archive and score a clip on CPU.

## Expanded · 300 prompts

Expanded 300 combines all prompts from Standard 150 with 150 new prompts. Each of the five challenges contributes 60 prompts. Each model generated fresh clips for the entire catalog, including the original 150 prompts.

| File | Contents |
| :--- | :--- |
| [Complete 300-prompt catalog](expanded300/prompts.csv) | All prompt text, IDs, categories and routing annotations in evaluator format |
| [150 additions](expanded300/new_prompts.csv) | New prompts only |
| [Category counts](expanded300/coverage_summary.csv) · [Metric counts](expanded300/metric_coverage.csv) | Original, added and combined counts |
| [TSA anchors](expanded300/tsa_anchors.json) | Semantic evidence for all 180 TSA-routed prompts |
| [Routing templates](expanded300/prompt_provenance.csv) | Each new prompt ID and its Standard 150 routing template |
| [Expanded leaderboard](../results/expanded300/leaderboard.csv) | Model scores and common-prompt counts |

An AI assistant drafted the 150 additions. Each uses a Standard 150 prompt as a template for assigning metrics. The new prompts describe different content and were not independently validated by human reviewers.

## Paraphrases · 81 pairs

The pairs table lists the `original_prompt` and `paraphrase_prompt` side by side. We used the same generation settings for both prompts in each pair. Match `source_prompt_id` to the [Standard 150 catalog](main150/prompts.csv) for the original annotations. Use the rewrite catalog for generation and scoring. [81 original–rewrite pairs](paraphrases81/pairs.csv) · [81 rewrites in evaluator format](paraphrases81/prompts.csv) · [Paired scores](../results/paraphrases81/paired_scores.csv)

## Generation settings

The [per-sample records](seeds.csv) cover 2,043 generations, including three runs of Standard 150 for each model. For the stability, expansion and paraphrase studies, we provide the prompts, generation settings and measured scores. [Model settings](generation_settings.json) · [Software environment](evaluation_environment.json) · [Generation commands](../generation/README.md)

The static transfer study uses 120 image prompts for BHI and TSA. The duration study scores five-second clips in full and over early or late two-second windows. [Image prompts](static120/prompts.csv) · [Static results](../results/static120/) · [Window scores](../results/clip_duration/per_item.csv)

## Human preferences

The study collected 2,700 judgments across 900 tasks. Each task records anonymous counts for the two model choices, tie and unsure. These counts support the majority, agreement and coverage analyses in the paper. [Task-level vote counts](../results/human/per_task.csv) · [Analysis](../analysis/human_preferences.py)

## Usage terms

**Prompts and annotations.** You may use the AlphaScope prompts and their annotations free of charge for research. This permission covers Standard 150, Expanded 300, the 81 paraphrase pairs and the 120 still-image prompts, including their category labels, motion and transparency annotations, metric assignments and TSA anchors.

**Generated videos.** The [450 Standard 150 clips](https://github.com/flystar1231/AlphaScope/releases/tag/main150) fall outside the code license and the prompt permission above. When reusing a clip, follow any output terms that apply to its generator and base model.

| Generator | Code license | Base model |
| :--- | :--- | :--- |
| [LayerFlow](https://huggingface.co/zjuJish/LayerFlow) | [MIT](https://github.com/SihuiJi/LayerFlow/blob/34e88a087ad5efdf0d0efb9832c0ae1efa39462c/LICENSE) | [CogVideoX-2b](https://huggingface.co/zai-org/CogVideoX-2b) |
| [TransPixeler](https://huggingface.co/wileewang/TransPixar) | [Adobe Research License](https://github.com/wileewang/TransPixeler/blob/a704f8037f5ceb93770eb432f9db847ad5a49c27/LICENSE.md) | [CogVideoX-5b](https://huggingface.co/zai-org/CogVideoX-5b/blob/main/LICENSE) |
| [Wan-Alpha](https://huggingface.co/htdong/Wan-Alpha-v2.0/tree/2e99c4e4154db797d18c55d852752ec53c3e1328) | [MIT](https://github.com/WeChatCV/Wan-Alpha/blob/9e5d0533da2dea390bbb0e50c59adfebe5613323/LICENSE) | [Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) |

The [optional generation adapters](../generation/README.md#video-checkpoints) load code and weights from the linked projects. Each project’s terms apply to its own materials.
