# AlphaScope evaluator specification

> Metric Spec: `1.23.0`  
> Evaluator: `0.24.0`  
> Video prompt catalog: `prompt/rgba_bench_core_v1_6.csv`  
> Public score contract: `[0,1]`, higher is better

## 1. Formal metric surface

The evaluator exposes exactly ten metrics:

| Metric | Construct | Routed prompts |
|---|---|---:|
| `ATC_interior` | temporal Alpha reliability in persistent interiors | 60 |
| `ATC_boundary` | temporal Alpha reliability near external contours | 60 |
| `BHI` | compositing-visible boundary contamination | 60 |
| `TSA` | prompt-conditioned transparency-semantic realization | 90 |
| `DASC` | requested dynamic-Alpha event fidelity | 30 |
| `TA` | rendered-content text alignment | 150 |
| `Naturalness` | visible structural and physical plausibility | 150 |
| `Aesthetic Quality` | VBench aesthetic quality | 150 |
| `Motion Smoothness` | VBench motion smoothness | 120 |
| `Temporal Flickering` | VBench temporal flickering | 106 |

The registry in `metric/core/registry.py` is authoritative. Prompt-level
`intended_metrics` routing is authoritative for applicability; a metric that is
not applicable to a prompt is not treated as a zero.

## 2. Input contract

Each evaluated model run is a canonical directory containing:

```text
<run>/
├── metadata/<prompt_id>.json
├── rgba_frames/<prompt_id>/*.png
└── rendered_white/<prompt_id>.mp4
```

RGBA PNG frames are the lossless source for Alpha-specific metrics. RGB is
straight/unassociated sRGB, Alpha is in `[0,1]`, and compositing calculations
are performed in linear sRGB. The rendered MP4 is used only by the applicable
rendered-video metrics.

The evaluator validates asset presence, frame readability, Alpha range,
spatial consistency, and occupancy before scoring. A failed input is
`invalid`. A valid input without enough evidence for an applicable metric is
`skipped`. Both are excluded from metric means and reported in coverage.

## 3. Metric definitions

### ATC-I and ATC-B

ATC uses three-frame, RGB-motion-compensated Alpha prediction. It measures
Alpha innovation that is not supported by the corresponding foreground RGB
trajectory. Smooth coherent changes remain valid, whereas isolated impulses,
contour breathing, and unsupported flicker produce error.

- ATC-I operates on persistent object interiors and small internal holes.
- ATC-B operates on the external contour band and retains the strongest
  spatially supported temporal event.

Raw error is mapped continuously to quality with a Hill function. Motion and
region coverage are reported as diagnostics.

### BHI

BHI evaluates soft boundary pixels using nearby high-Alpha foreground
references. It tests black-, white-, and local-matte contamination hypotheses,
then measures the visible residual on black and white composites in Oklab.
Spatially coherent residuals are pooled across the contour and frames and
converted to a quality score.

### TSA

TSA evaluates whether the requested transparency mechanism is realized, not
whether Alpha is merely low. Every routed prompt has a verified semantic anchor
in `prompt/tsa_semantic_anchors_v1.json`. The anchor selects one of three
contracts: transmissive material, diffuse medium, or emissive effect.

The evaluator extracts deterministic RGB–Alpha structural evidence from four
sampled frames and applies the frozen 13-feature model in
`metric/models/tsa_v7_formal.json`. The resulting sigmoid value is the public
TSA score.

### DASC

DASC is routed only to prompts that request a dynamic opacity event. It checks
the direction, magnitude, timing, and stage completion of appear, disappear,
fade, pulse, and flicker patterns using the prompt's frozen temporal contract.
Static opacity quality is outside this metric.

### TA and Naturalness

TA and Naturalness use deterministic Qwen3-VL-8B judgments over eight
chronological inspection frames composited on a fixed black/white split.

- TA sees the text and evaluates visible subject, count, attributes, action,
  and relations. Missing major requirements cap the raw score at 2.
- Naturalness does not see the text and evaluates visible structure, identity
  consistency, deformation, and physical plausibility.

Both judges return an integer from 1 to 5. The public score is `(raw - 1) / 4`.

### VBench metrics

`Aesthetic Quality`, `Motion Smoothness`, and `Temporal Flickering` use their
official VBench implementations and native `[0,1]` outputs. They are reported
only on their routed subsets.

## 4. Frozen dependencies

- Qwen3-VL-8B-Instruct: TA and Naturalness.
- VBench Aesthetic Quality dependency.
- VBench Motion Smoothness dependency.
- `tsa_v7_formal.json`: TSA frozen lightweight model.

Weights for the first three dependencies are deliberately not included. Their
expected files are defined by `metric/models/model_registry.py`.

## 5. Output and aggregation

Each prompt produces a JSON record containing input identity, validation
status, prompt and generation metadata, routed metric payloads, metric values,
diagnostics, and version metadata. Metric values are accepted only when finite
and inside `[0,1]`.

Model-level reporting uses the arithmetic mean over `ok` records for each
metric. Cross-model tables use the strict common prompt subset so every value
in a row has the same prompt denominator. Coverage is always reported
separately. The ten constructs are not averaged into a single overall score.

`--reuse-eval-dir` may reuse a payload only when Metric Spec versions match and
the prompt text, model identity, generation metadata, and resolved RGBA source
all match exactly.

## 6. Reproduction

From the `alphascope/` directory:

```bash
python -m metric.evaluate \
  --run-dir output/<run_name> \
  --prompt-csv prompt/rgba_bench_core_v1_6.csv \
  --eval-name <eval_name> \
  --eval-root evaluations \
  --metrics all \
  --device cuda
```

The formal configuration is `metric/config/defaults.yaml`. Final results are
under `evaluations/metric_spec_1_23_0/evaluator_0_24_0/`.
