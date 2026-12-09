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

### Inside the generators

| Generator | Where to look |
| :--- | :--- |
| [LayerFlow](../model/models/LayerFlow/) | [alphascope/](../model/models/LayerFlow/alphascope/) connects the benchmark launcher to LayerFlow. The upstream [sat/](../model/models/LayerFlow/sat/) tree includes inference configurations, the diffusion model and the video autoencoder. |
| [TransPixeler](../model/models/TransPixeler/) | [CogVideoX/](../model/models/TransPixeler/CogVideoX/) contains its inference command, RGBA pipeline and output conversion. |
| [Wan-Alpha](../model/models/Wan-Alpha/) | [experiments/common/](../model/models/Wan-Alpha/experiments/common/) runs the model’s two-pass generation. [wan/](../model/models/Wan-Alpha/wan/) contains the model configuration, network modules, distributed execution and sampling utilities. |
| [Still-image generators](../model/models/T2I/) | [AlphaVAE/](../model/models/T2I/AlphaVAE/), [LayerDiffuse/](../model/models/T2I/LayerDiffuse/) and [OmniAlpha/](../model/models/T2I/OmniAlpha/) each have a benchmark entry point. They share file handling in [common/](../model/models/T2I/common/). [scripts/](../model/models/T2I/scripts/) covers setup, downloads, execution and validation. [manifests/](../model/models/T2I/manifests/) records upstream revisions and [patches/](../model/models/T2I/patches/) contains the OmniAlpha runtime patch. |

## Published results

| Directory | Contents |
| :--- | :--- |
| [results/main150](../results/main150/) | Original video leaderboard, coverage and per-video scores. |
| [results/expanded300](../results/expanded300/) | The full 300-prompt leaderboard and original-versus-new comparison. [new150/](../results/expanded300/new150/) gives the scores for the 150 additions alone. |
| [results/paraphrases81](../results/paraphrases81/) | Paired scores and model differences under prompt rewriting. |
| [results/seeded_runs](../results/seeded_runs/) | Per-item scores shared by the seeded experiments, keyed by cohort, model, prompt ID and seed. |
| [results/three_seeds](../results/three_seeds/) | Means, standard deviations, pairwise comparisons and ranking checks. [1234/](../results/three_seeds/1234/), [2345/](../results/three_seeds/2345/) and [3456/](../results/three_seeds/3456/) contain the individual runs’ comparison tables. |
| [results/human](../results/human/) | Four anonymous vote counts per task and agreement statistics per metric. |
| [results/static120](../results/static120/) | Per-image scores for [BHI](../results/static120/bhi/) and [TSA](../results/static120/tsa/). |
| [results/clip_duration](../results/clip_duration/) | Scores for five-second clips and their early and late two-second windows. [full/](../results/clip_duration/full/) summarizes scores across windows. [paired/](../results/clip_duration/paired/) also reports differences for matched clips. |
| [results/diagnostics](../results/diagnostics/) | Category and event breakdowns, bootstrap intervals, threshold sensitivity, and controlled metric checks. |
| [results/controls](../results/controls/) | [flow_difference_human/](../results/controls/flow_difference_human/) compares an optical-flow baseline with human preferences, overall and by model pair. |

The original paper Overview and the crystal-butterfly comparison are in [docs/assets](assets/). For command-line examples, see the [evaluation guide](reproduce.md).
