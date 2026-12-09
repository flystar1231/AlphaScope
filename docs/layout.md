# Repository guide

| Directory | Contents |
| :--- | :--- |
| [data](../data/) | Prompt text and annotations, TSA anchors, generation settings and recorded sampler seeds. |
| [model](../model/) | Generation adapters and output normalization. Use this to generate a model’s RGBA clips. |
| [eval](../eval/) | The ten metrics, runtime configuration, tests and the fitted TSA weights. Use this to score normalized clips. |
| [analysis](../analysis/) | Commands that rebuild the reported tables from released scores or vote counts. |
| [results](../results/) | Per-item scores, model comparisons, human votes and statistical summaries. |
| [docs](./) | Reproduction instructions and figures used by the repository. |

## Datasets

| Directory | What to open |
| :--- | :--- |
| [data/main150](../data/main150/) | The paper’s 150-prompt video suite, its semantic anchors and historical seed records. |
| [data/expanded300](../data/expanded300/) | The full 300-prompt suite, the 150 additions alone, the category counts, prompt provenance and semantic anchors. |
| [data/paraphrases81](../data/paraphrases81/) | The original–rewrite pairs, rewrites in evaluator format, original prompt subset and semantic anchors. |
| [data/static120](../data/static120/) | The 120 prompts used for still-image transfer. |
| [data/tsa](../data/tsa/) | Feature vectors and auxiliary preference constraints for refitting the TSA head. |

## Generation and evaluation

| Directory | Contents |
| :--- | :--- |
| [model/tools](../model/tools/) | Video and image launchers, RGBA output utilities and normalization to the evaluation format. |
| [model/models](../model/models/) | Model-specific code for LayerFlow, TransPixeler and Wan-Alpha. [T2I](../model/models/T2I/) contains static-image adapters, setup scripts, patches and pinned upstream revisions. |
| [eval/metric](../eval/metric/) | Evaluator and comparison entry points. [core](../eval/metric/core/) handles data and aggregation, [metrics](../eval/metric/metrics/) implements the scores, [models](../eval/metric/models/) runs and loads scoring models, and [config](../eval/metric/config/) contains dataset settings. |
| [eval/weights](../eval/weights/) | The fitted TSA head distributed with the evaluator. |
| [eval/tools](../eval/tools/) | Static-image scoring, controlled metric checks and breakdowns by category or event. |
| [eval/tests](../eval/tests/) | Regression tests for metrics, data contracts and video input. |
| [eval/docs](../eval/docs/) | Metric definitions, evaluation protocol and static-image transfer details. |

## Published results

| Directory | Contents |
| :--- | :--- |
| [results/main150](../results/main150/) | Original video leaderboard, coverage and per-video scores. |
| [results/expanded300](../results/expanded300/) | The 300-prompt leaderboard, original versus new prompts, and a separate table for the 150 additions. |
| [results/paraphrases81](../results/paraphrases81/) | Paired scores and model differences under prompt rewriting. |
| [results/seeded_runs](../results/seeded_runs/) | Per-item scores shared by the seeded experiments, keyed by cohort, model, prompt ID and seed. |
| [results/three_seeds](../results/three_seeds/) | Seed-level means, standard deviations, pairwise comparisons and ranking checks. |
| [results/human](../results/human/) | Four anonymous vote counts per task and agreement statistics per metric. |
| [results/static120](../results/static120/) | Per-image BHI and TSA scores. |
| [results/clip_duration](../results/clip_duration/) | Five-second clips and early or late two-second windows. |
| [results/diagnostics](../results/diagnostics/) | Category and event breakdowns, bootstrap intervals, threshold sensitivity, and controlled metric checks. |
| [results/controls](../results/controls/) | Optical-flow difference control and its human-preference comparison. |

The original paper Overview and the crystal-butterfly comparison are in [docs/assets](assets/). For command-line examples, see the [evaluation guide](reproduce.md).
