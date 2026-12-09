# Reproducing AlphaScope

The paper uses Metric Spec **1.23.0** and Evaluator **0.24.0**. Run commands from the repository root unless a block changes directories.

## Rebuild the paper tables

Python 3.10+ and its standard library are sufficient. Each command prints a CSV.

```sh
python3 analysis/leaderboards.py --cohort paper150
python3 analysis/leaderboards.py --cohort pooled300 --seed 1234
python3 analysis/three_seeds.py
python3 analysis/human_preferences.py
```

Two values to check are Wan-Alpha’s main ATC-I (**0.9767**, 60/60 usable prompts) and TransPixeler’s pooled-300 BHI (**0.7389**, 118/120). The pooled table includes fresh generations of the original 150 prompts at seed 1234. The historical main runs have incomplete seed and environment records. [Data and seed records](../data/README.md) · [Result files](../results/README.md)

## Rescore an archived clip

Download `alphascope-main150.tar.gz` and `alphascope-main150.sha256` from the [dataset release](https://github.com/flystar1231/AlphaScope/releases/tag/review-v0.1.0) into the repository root. Check the archive, extract it and install the CPU dependencies in your Python environment.

```sh
shasum -a 256 -c alphascope-main150.sha256
mkdir -p eval/media
tar -xzf alphascope-main150.tar.gz -C eval/media --strip-components=1
python3 -m pip install -r eval/requirements-cpu.txt
```

Score the rotating red apple from Wan-Alpha. This example reads its RGBA frames and computes interior temporal consistency and boundary halo incidence. BHI should round to **0.740125**.

```sh
cd eval
python3 -m metric.evaluate --run-dir media/video/Wan-Alpha \
  --prompt-csv prompt/rgba_bench_core_v1_6.csv --prompt-id rgba_full_0001 \
  --metrics ATC_interior BHI --device cpu --eval-name smoke --eval-root ../work/evaluations
```

All five alpha metrics run on CPU. The full ten-metric evaluation also uses external models for the rendered-video controls. In a compatible Torch/CUDA environment, run the following from `eval/`.

```sh
python3 -m pip install -r requirements.txt
python3 -m pip install --no-deps vbench==0.1.5
python3 metric/models/download_models.py --all
python3 -m metric.evaluate --run-dir media/video/Wan-Alpha \
  --prompt-csv prompt/rgba_bench_core_v1_6.csv --metrics all --device cuda \
  --eval-name wan-alpha-main --eval-root ../work/evaluations
```

## Evaluate your own model

Generate clips for the [annotated prompt catalog](../eval/prompt/rgba_bench_core_v1_6.csv) and preserve each prompt ID. The [generation guide](../model/README.md) covers checkpoint setup, generator commands and normalization to the benchmark’s 16-frame, 8 fps, 720 × 480 RGBA layout.

For normalized output at `work/normalized/my-model`, run the five alpha metrics with the command below from `eval/`. The routing annotations determine which metrics apply to each prompt.

```sh
python3 -m metric.evaluate --run-dir ../work/normalized/my-model \
  --prompt-csv prompt/rgba_bench_core_v1_6.csv \
  --metrics ATC_interior ATC_boundary BHI TSA DASC --device cpu \
  --eval-name my-model-alpha --eval-root ../work/evaluations
```

For the 300-prompt experiment, pair the combined catalog with `--config metric/config/pooled300.yaml`. The paired-rewrite study uses `metric/config/paraphrase81.yaml`. [Additional prompt catalogs and generation seeds](../data/README.md#additional-experiments)

## Metric implementations

| Supplement section | Metric | Implementation |
| :--- | :--- | :--- |
| D.1 | ATC-I and ATC-B · interior and boundary temporal consistency | [Flow alignment and alpha consistency](../eval/metric/metrics/alpha_lowlevel.py) |
| D.2 | BHI · boundary halo incidence | [Compositing artifacts](../eval/metric/metrics/alpha_boundary_quality.py) |
| D.3 | TSA · transparency semantic alignment | [Semantic evidence](../eval/metric/metrics/tsa.py) · [Frozen scoring head](../eval/eval_model_weights/tsa_v7_formal.json) |
| D.4 | DASC · dynamic alpha semantic consistency | [Event scoring](../eval/metric/metrics/dasc.py) |

To refit the TSA head from the 13-dimensional features and auxiliary training pairs, install the CPU requirements and run `python3 analysis/refit_tsa.py` from the repository root. It also checks all 90 held-out predictions. Run `python3 -m unittest discover -s tests` from `eval/` for the evaluator tests. [TSA calibration data](../data/tsa) · [Metric specification](../eval/docs/alphavbench_metrics_v1_23_definition.md) · [Evaluation protocol](../eval/docs/alphavbench_formal_protocol_v1_23.md)
