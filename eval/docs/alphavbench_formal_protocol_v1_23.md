# AlphaScope formal evaluation protocol v1.23

> Date: 2026-07-26  
> Metric Spec: `1.23.0`  
> Evaluator: `0.24.0`  
> Prompt catalog: 150 prompts in `prompt/rgba_bench_core_v1_6.csv`

The formal suite contains ten higher-is-better metrics in `[0,1]`:
`ATC_interior`, `ATC_boundary`, `BHI`, `TSA`, `DASC`, `TA`,
`Naturalness`, `Aesthetic Quality`, `Motion Smoothness`, and
`Temporal Flickering`.

Prompt annotations route each sample only to applicable metrics. An
inapplicable metric is absent rather than assigned zero. Model comparison uses
the strict common prompt subset per metric and reports coverage separately.
There is no arithmetic overall score across the ten distinct constructs.

Alpha-specific metrics read lossless straight/unassociated RGBA frames.
Compositing calculations use linear sRGB. TA and Naturalness use deterministic
Qwen3-VL judgments on black/white split inspection views; their raw 1–5 levels
are exposed as `(raw - 1) / 4`. The three VBench metrics use their official
implementations.

The formal video leaderboard is stored under
`evaluations/metric_spec_1_23_0/evaluator_0_24_0/comparisons/native_model_formal_v1_23_20260726/`.
The ten-metric human-alignment study is stored under
`evaluations/metric_spec_1_23_0/evaluator_0_24_0/human_studies/ten_metric_human_alignment_20260726/`.
Static BHI and TSA transfer results are stored under
`evaluations/metric_spec_1_23_0/evaluator_0_24_0/audits/`.

Only the registered ten-metric protocol is included in this release folder.
