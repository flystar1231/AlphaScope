# AlphaScope model dependencies

Model weights are intentionally excluded from this release folder. The formal
evaluator uses three dependency groups:

- `qwen3_vl_8b`: Qwen3-VL-8B-Instruct for TA and Naturalness.
- `vbench_aesthetic_quality`: VBench Aesthetic Quality dependencies.
- `vbench_motion_smoothness`: VBench Motion Smoothness dependencies.

TSA uses the frozen lightweight model in `tsa_v7_formal.json`; it does not
invoke the VLM. ATC-I, ATC-B, BHI, DASC, and Temporal Flickering do not require
additional weights managed by this registry.

From the `alphascope/` directory:

```bash
python metric/models/download_models.py --list
python metric/models/download_models.py --check --all
python metric/models/download_models.py --all
```

Downloaded weights live below `metric/models/` and are ignored by the release
manifest. `model_registry.py` records the expected files and minimum integrity
checks so the evaluator fails explicitly when a dependency is incomplete.
