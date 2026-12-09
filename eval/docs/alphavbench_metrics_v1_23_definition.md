# AlphaScope Metric Spec 1.23.0: unified public score range

> Evaluator: `0.24.0`  
> Prompt catalog: `prompt/rgba_bench_core_v1_6.csv` (150 prompts)  
> Status: ten formal metrics, all in `[0,1]`

## Formal contract

Metric Spec 1.23 defines every public AlphaScope value in `[0,1]`, with higher
always better. Prompt annotations route each sample only to applicable metrics,
and cross-model comparison uses a strict common prompt subset per metric.

The formal metric surface remains:

`ATC_interior`, `ATC_boundary`, `BHI`, `TSA`, `DASC`, `TA`, `Naturalness`,
`Aesthetic Quality`, `Motion Smoothness`, and `Temporal Flickering`.

## Transparency Semantic Alignment

Transparency Semantic Alignment (TSA) is an Alpha-specific metric for whether
the transparent material or effect requested by a prompt is actually realized
through joint RGB--Alpha compositing. It is not a measurement of mean Alpha and
does not reward an output merely because its Alpha values are small.

TSA requires both:

1. the requested carrier, object, material, or effect remains recognizably
   instantiated; and
2. its RGB--Alpha structure exhibits the requested transparency mechanism,
   rather than an opaque paint-like rendering, a uniformly faded silhouette,
   or a near-invisible trace.

The 90 routed video prompts use one of three prompt-conditioned semantic
contracts:

- `transmissive_material` for glass, crystal, water, ice, lenses, and related
  materials;
- `diffuse_medium` for smoke, fog, dust, and related volumetric media;
- `emissive_effect` for flames, energy, holograms, portals, and related
  luminous effects.

These contracts are internal diagnostic strata of the single TSA metric, not
additional leaderboard columns. The frozen prompt-level definitions are stored
in `prompt/tsa_semantic_anchors_v1.json`. Each anchor records the requested
carrier, required structure, material and interaction evidence, topology check,
forbidden shortcuts, and a prompt hash. The evaluator verifies the prompt and
contract before extracting deterministic RGBA evidence and applying the frozen
TSA-v7 preference model.

TSA is distinct from its neighboring metrics:

- TA evaluates general subject, count, action, and relation alignment;
- TSA evaluates realization of the requested transparency mechanism;
- DASC evaluates the temporal course of requested dynamic-Alpha events;
- ATC and BHI evaluate temporal Alpha reliability and compositing artifacts.

On the completed human study, TSA-v7 agrees with decisive human majority
preferences on 64/81 valid pairwise tasks (79.0%). The complete task-level and
metric-level results are stored under
`evaluations/metric_spec_1_23_0/evaluator_0_24_0/human_studies/ten_metric_human_alignment_20260726/`.

## Public scale

TSA-v7 returns its frozen-reference sigmoid value directly:

\[
Q_{\mathrm{TSA}}=\operatorname{sigmoid}(z).
\]

TA and Naturalness use frozen discrete 1--5 VLM judgments. Their public values
are:

\[
Q_{\mathrm{TA}}=\frac{r_{\mathrm{TA,capped}}-1}{4},
\qquad
Q_{\mathrm{Naturalness}}=\frac{r_{\mathrm{Naturalness}}-1}{4}.
\]

TA's existing major-requirement rule is applied before normalization: when a
required main object, count, action, or relation is absent,
\(r_{\mathrm{TA,capped}}\leq2\), hence \(Q_{\mathrm{TA}}\leq0.25\).

The original judge level, the capped TA level, and the mapping remain in each
metric payload's `details`. The other seven metrics use their native `[0,1]`
values.

## Reporting rule

A common range improves table readability but does not define a cross-metric
arithmetic total. The ten rows measure different constructs and use different
routed subsets, so coverage and per-metric denominators must remain explicit.

## Formal three-model result

All entries below are strict three-model common-subset means in `[0,1]`.

| Metric | LayerFlow | TransPixeler | Wan-Alpha |
|---|---:|---:|---:|
| ATC_interior | 0.4703 | 0.9315 | **0.9767** |
| ATC_boundary | 0.5314 | 0.7665 | **0.9746** |
| BHI | 0.3936 | 0.6605 | **0.7084** |
| TSA | 0.4032 | 0.5418 | **0.5886** |
| DASC | 0.1390 | 0.1436 | **0.2590** |
| TA | 0.7717 | **0.9067** | 0.8800 |
| Naturalness | 0.8517 | 0.9233 | **0.9267** |
| Aesthetic Quality | 0.4056 | 0.4645 | **0.5171** |
| Motion Smoothness | 0.9631 | 0.9826 | **0.9933** |
| Temporal Flickering | 0.9631 | 0.9774 | **0.9910** |

The paper-facing result is stored in
`evaluations/metric_spec_1_23_0/evaluator_0_24_0/comparisons/native_model_formal_v1_23_20260726/`.

The complete operational definitions, input contract, dependencies, skip
rules, and aggregation protocol are specified in `docs/evaluator_spec_v1.md`.
