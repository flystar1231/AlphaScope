# AlphaScope evaluator

[Install the CPU or GPU environment](../README.md#installation) · [Run all ten metrics](../docs/reproduce.md#run-all-ten-metrics)

Score normalized RGBA outputs with `python -m metric.evaluate` from this directory. The input for each prompt is a sequence of straight RGBA frames, its white-background render and a metadata file. The evaluator selects applicable metrics from the prompt annotations. [Evaluate your own model](../docs/reproduce.md#evaluate-your-own-model) · [Rescore a baseline clip on CPU](../docs/reproduce.md#rescore-the-original-model-outputs)

| Prompt set | Prompts and annotations | Configuration |
| :--- | :--- | :--- |
| Standard 150 | [150 prompts](../data/main150/prompts.csv) | [Default settings](metric/config/defaults.yaml) |
| Expanded 300 | [300 prompts](../data/expanded300/prompts.csv) | [Expanded-set anchors](metric/config/expanded300.yaml) |
| Paraphrases | [81 rewrites](../data/paraphrases81/prompts.csv) | [Paired-study anchors](metric/config/paraphrase81.yaml) |

[Metric definitions](docs/metrics.md) · [Scoring protocol](docs/protocol.md) · [Repository guide](../docs/layout.md)
