# Repository guide

[Setup](../setup.sh) creates a [benchmark environment](../eval/README.md) for scoring your own outputs or a [reproduction environment](reproduce.md) for the paper. Choose a generator only when you need new baseline videos.

| Directory | Contents |
| :--- | :--- |
| [data](../data/) | Prompt text and annotations, TSA anchors, generation settings and sampling records. |
| [eval](../eval/) | The ten metrics, runtime configuration, tests and the fitted TSA weights. Use this to score normalized clips. |
| [analysis](../analysis/) | Commands that rebuild the reported tables from released scores or vote counts. |
| [results](../results/) | Per-item scores, model comparisons, human votes and statistical summaries. |
| [generation](../generation/) | Optional adapters, upstream setup and RGBA normalization for baseline reproduction. |
| [docs](./) | Reproduction instructions and figures used by the repository. |

## Prompt sets and experiment records

| Directory | What to open |
| :--- | :--- |
| [data/main150](../data/main150/) | The 150 prompts used in the main experiment, their semantic anchors and the original sampling records. |
| [data/expanded300](../data/expanded300/) | The Expanded 300 benchmark, the 150 additions alone, the category counts, prompt provenance and semantic anchors. |
| [data/paraphrases81](../data/paraphrases81/) | The original–rewrite pairs, rewrites in evaluator format, original prompt IDs and semantic anchors. |
| [data/static120](../data/static120/) | The 120 prompts used for still-image transfer. |
| [data/tsa](../data/tsa/) | Feature vectors and auxiliary preference constraints for refitting the TSA head. |

## Generation and evaluation

| Directory | Contents |
| :--- | :--- |
| [eval/metric](../eval/metric/) | Evaluator and comparison entry points. [core](../eval/metric/core/) handles data and aggregation, [metrics](../eval/metric/metrics/) implements the scores, [models](../eval/metric/models/) runs and loads scoring models, and [config](../eval/metric/config/) contains the metric settings for each prompt set. |
| [eval/weights](../eval/weights/) | The fitted TSA head distributed with the evaluator. |
| [eval/tools](../eval/tools/) | Static-image scoring, controlled metric checks and breakdowns by category or event. |
| [eval/tests](../eval/tests/) | Regression tests for metrics, data contracts and video input. |
| [eval/docs](../eval/docs/) | Metric definitions, evaluation protocol and static-image transfer details. |

### Optional baseline generation

[Setup](../generation/setup_models.py) fetches selected upstream revisions into `work/upstream/`. [The launcher](../generation/generate.sh) reads the prompt sets in `data/`. [Normalization](../generation/normalize_rgba_run.py) converts native videos to the evaluator’s common frame size and sampling rate.

| Baseline | Adapter |
| :--- | :--- |
| LayerFlow | [Launcher](../generation/run_layerflow.py) resolves checkpoint paths for SAT. [Prompt adapter](../generation/layerflow_adapter.py) builds foreground, background and composite prompts. |
| TransPixeler | [Batch adapter](../generation/run_transpixeler_batch.py) loads the upstream CogVideoX pipeline and RGBA LoRA. |
| Wan-Alpha | [Distributed adapter](../generation/run_wan_alpha.py) runs two-GPU inference and converts the predicted matte into alpha frames. |
| Static transfer | [Image adapters](../generation/images/) run LayerDiffuse, AlphaVAE and OmniAlpha on the 120 still-image prompts. |

## Published results

| Directory | Contents |
| :--- | :--- |
| [results/main150](../results/main150/) | Standard 150 leaderboard, coverage and per-video scores. |
| [results/expanded300](../results/expanded300/) | Expanded 300 leaderboard and original-versus-new comparison. [new150/](../results/expanded300/new150/) gives the scores for the 150 additions alone. |
| [results/paraphrases81](../results/paraphrases81/) | Paired scores and model differences under prompt rewriting. |
| [Per-item results](../results/seeded_runs/) | Scores for each cohort, model, prompt and run. |
| [Repeated runs](../results/three_seeds/) | Comparison tables for each run, means, standard deviations, pairwise comparisons and ranking checks. |
| [results/human](../results/human/) | Four anonymous vote counts per task and agreement statistics per metric. |
| [results/static120](../results/static120/) | Per-image scores for [BHI](../results/static120/bhi/) and [TSA](../results/static120/tsa/). |
| [results/clip_duration](../results/clip_duration/) | Scores for five-second clips and their early and late two-second windows. [full/](../results/clip_duration/full/) summarizes scores across windows. [paired/](../results/clip_duration/paired/) also reports differences for matched clips. |
| [results/diagnostics](../results/diagnostics/) | Category and event breakdowns, bootstrap intervals, threshold sensitivity, and controlled metric checks. |
| [results/controls](../results/controls/) | [flow_difference_human/](../results/controls/flow_difference_human/) compares an optical-flow baseline with human preferences, overall and by model pair. |

The overview figure and radar charts are in [docs/assets](assets/). For command-line examples, see the [evaluation guide](reproduce.md).
