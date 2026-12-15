# AlphaScope evaluator specification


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

The five alpha-specific metrics read lossless RGBA PNG frames with straight
(unassociated) sRGB values and alpha in `[0, 1]`. TA and Naturalness also
read these frames. Only the three VBench metrics read `rendered_white/`.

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
whether Alpha is merely low. Every routed prompt has a semantic anchor
in `../data/main150/tsa_anchors.json`. The anchor selects one of three
contracts: transmissive material, diffuse medium, or emissive effect.

The evaluator extracts deterministic RGB–Alpha structural evidence from four
sampled frames and applies the frozen 13-feature model in
`metric/models/tsa_weights.json`. The resulting sigmoid value is the public
TSA score.

### DASC

DASC is routed only to prompts that request a dynamic opacity event. It checks
the direction, magnitude, timing, and stage completion of appear, disappear,
fade, pulse, and flicker patterns using the prompt's frozen temporal contract.
Static opacity quality is outside this metric.

### TA and Naturalness

TA and Naturalness use deterministic Qwen3-VL-8B judgments over eight
chronological inspection frames. The evaluator converts RGB to linear light,
composites over a split background (black left, white right), then converts
the result back to sRGB for Qwen3-VL.

- TA sees the text and evaluates visible subject, count, attributes, action,
  and relations. Missing major requirements cap the raw score at 2.
- Naturalness does not see the text and evaluates visible structure, identity
  consistency, deformation, and physical plausibility.

Both judges return an integer from 1 to 5. The public score is `(raw - 1) / 4`.

### VBench metrics

`Aesthetic Quality`, `Motion Smoothness`, and `Temporal Flickering` use the
official VBench implementations on the white-background MP4. To match the
paper, the normalizer computes `alpha * rgb + (1 - alpha)` directly on
encoded sRGB values in `[0, 1]` before video encoding. Each metric retains
its native `[0, 1]` score and is reported only on its routed subset.

## 4. Frozen dependencies

- Qwen3-VL-8B-Instruct: TA and Naturalness.
- VBench Aesthetic Quality dependency.
- VBench Motion Smoothness dependency.
- `tsa_weights.json`: TSA frozen lightweight model.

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

Run from `eval/`.

```bash
python -m metric.evaluate \
  --run-dir output/<run_name> \
  --prompt-csv ../data/main150/prompts.csv \
  --eval-name <eval_name> \
  --eval-root ../work/evaluations \
  --metrics all \
  --device cuda
```

The formal configuration is `metric/config/defaults.yaml`. Final results are
under `work/evaluations/runs/<eval_name>/` in the repository root.
